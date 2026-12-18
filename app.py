import os
import glob
import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay, adjusted_rand_score,
)

st.set_page_config(page_title="Fingerprint Pattern Classifier", page_icon="🖐️", layout="wide")

IMAGE_SIZE = (128, 128)
CLASS_FOLDERS = {"class1_arc": "Arch", "class3_loop": "Loop", "class2_whorl": "Whorl"}
LABELS = ["Arch", "Loop", "Whorl"]


# ---------------------------------------------------------------- features
def hog_features(gray_image):
    gray_image = cv2.resize(gray_image, IMAGE_SIZE)
    return gray_image, hog(
        gray_image, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm="L2-Hys",
    )


def extract_features(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, None
    return hog_features(image)


def image_hash(image):
    return hashlib.md5(image.tobytes()).hexdigest()


def load_images(folder, excluded_hashes=None):
    X, y, paths, hashes = [], [], [], set()
    excluded_hashes = excluded_hashes or set()
    for class_folder, class_name in CLASS_FOLDERS.items():
        for p in glob.glob(os.path.join(folder, class_folder, "*")):
            image, features = extract_features(p)
            if image is None:
                continue
            h = image_hash(image)
            if h in excluded_hashes or h in hashes:
                continue
            hashes.add(h)
            X.append(features)
            y.append(class_name)
            paths.append(p)
    return np.array(X), np.array(y), paths, hashes


# ---------------------------------------------------------------- data + models
@st.cache_resource(show_spinner="Downloading dataset (first run only)...")
def get_dataset_path():
    # DATASET_DIR lets you point to a local copy and skip the download
    local = os.environ.get("DATASET_DIR")
    if local:
        return local
    import kagglehub
    return kagglehub.dataset_download("baracuda0118/nist-db4-fingerprint-pattern")


def find_dirs(dataset_path):
    for root, dirs, _ in os.walk(dataset_path):
        if "train_set" in dirs and "test_set" in dirs:
            return os.path.join(root, "train_set"), os.path.join(root, "test_set")
    raise FileNotFoundError("train_set / test_set folders not found in the dataset.")


@st.cache_resource(show_spinner="Extracting HOG features and training models (first run only)...")
def train_everything():
    train_dir, test_dir = find_dirs(get_dataset_path())
    X_train, y_train, train_paths, train_hashes = load_images(train_dir)
    X_test, y_test, test_paths, _ = load_images(test_dir, excluded_hashes=train_hashes)

    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
    knn.fit(X_train, y_train)
    svm.fit(X_train, y_train)

    return dict(
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        train_paths=train_paths, test_paths=test_paths,
        models={"KNN": knn, "SVM": svm},
        preds={"KNN": knn.predict(X_test), "SVM": svm.predict(X_test)},
    )


def metrics_row(name, y_true, y_pred):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


@st.cache_data(show_spinner="Running 5-fold cross-validation...")
def run_cv(_data):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = {}
    for name, model in _data["models"].items():
        out[name] = cross_val_score(model, _data["X_train"], _data["y_train"], cv=cv, scoring="accuracy")
    return out


@st.cache_data(show_spinner="Running K-Means...")
def run_kmeans(_data):
    X = StandardScaler().fit_transform(_data["X_train"])
    clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)
    X_2d = PCA(n_components=2, random_state=42).fit_transform(X)
    return clusters, X_2d, adjusted_rand_score(_data["y_train"], clusters)


# ---------------------------------------------------------------- UI
st.title("🖐️ Fingerprint Pattern Classification")
st.caption("Pattern Recognition project · HOG features · KNN / SVM / K-Means · NIST DB4 (Arch, Loop, Whorl)")

try:
    data = train_everything()
except Exception as e:
    st.error(f"Could not load the dataset / train the models: {e}")
    st.stop()

with st.sidebar:
    st.header("Dataset")
    st.metric("Training images", len(data["X_train"]))
    st.metric("Testing images", len(data["X_test"]))
    st.metric("Features per image", data["X_train"].shape[1])
    st.write("Class counts (train):")
    st.dataframe(pd.Series(data["y_train"]).value_counts().rename("count"))

tab_predict, tab_eval, tab_cluster = st.tabs(["🔍 Predict", "📊 Evaluation", "🧩 K-Means"])

# ---- Predict
with tab_predict:
    left, right = st.columns([1, 1])
    with left:
        model_name = st.radio("Model", ["SVM", "KNN"], horizontal=True)
        source = st.radio("Image source", ["Upload an image", "Random test image"], horizontal=True)

        gray, true_label = None, None
        if source == "Upload an image":
            up = st.file_uploader("Upload a fingerprint (JPG / PNG / BMP)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
            if up is not None:
                arr = np.frombuffer(up.read(), np.uint8)
                gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    st.error("Could not read this image.")
        else:
            if st.button("🎲 Pick a random test image"):
                st.session_state["rand_idx"] = int(np.random.randint(len(data["test_paths"])))
            idx = st.session_state.get("rand_idx")
            if idx is not None:
                gray = cv2.imread(data["test_paths"][idx], cv2.IMREAD_GRAYSCALE)
                true_label = data["y_test"][idx]

    with right:
        if gray is not None:
            img128, feats = hog_features(gray)
            pred = data["models"][model_name].predict(feats.reshape(1, -1))[0]
            st.image(img128, caption="Preprocessed image (grayscale, 128×128)", width=300, clamp=True)
            st.success(f"Predicted pattern: **{pred}**  (model: {model_name})")
            if true_label is not None:
                (st.success if true_label == pred else st.error)(f"Actual class: **{true_label}**")
        else:
            st.info("Upload an image or pick a random test image to get a prediction.")

# ---- Evaluation
with tab_eval:
    st.subheader("Test-set metrics (macro-averaged)")
    results = pd.DataFrame([metrics_row(n, data["y_test"], p) for n, p in data["preds"].items()])
    st.dataframe(results.round(4), hide_index=True, width="stretch")
    st.bar_chart(results.set_index("Model")["Accuracy"])

    st.subheader("Confusion matrices")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, pred) in zip(axes, data["preds"].items()):
        ConfusionMatrixDisplay.from_predictions(
            data["y_test"], pred, labels=LABELS, display_labels=LABELS, cmap="Blues", ax=ax)
        ax.set_title(f"{name} Confusion Matrix")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Classification reports")
    c1, c2 = st.columns(2)
    for col, (name, pred) in zip((c1, c2), data["preds"].items()):
        with col:
            st.markdown(f"**{name}**")
            rep = classification_report(data["y_test"], pred, labels=LABELS, zero_division=0, output_dict=True)
            st.dataframe(pd.DataFrame(rep).T.round(3))

    st.subheader("5-fold cross-validation (training set)")
    if st.button("Run cross-validation"):
        cv_scores = run_cv(data)
        st.dataframe(pd.DataFrame({
            "Model": list(cv_scores),
            "Mean CV Accuracy": [s.mean() for s in cv_scores.values()],
            "Std": [s.std() for s in cv_scores.values()],
            "Fold scores": [", ".join(f"{v:.3f}" for v in s) for s in cv_scores.values()],
        }).round(4), hide_index=True, width="stretch")

# ---- K-Means
with tab_cluster:
    st.write("K-Means groups the training features into 3 clusters **without using labels**. "
             "PCA is only used to draw them in 2D.")
    if st.button("Run K-Means"):
        clusters, X_2d, ari = run_kmeans(data)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=clusters, s=10)
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_title("Fingerprint Clusters using K-Means")
        st.pyplot(fig)
        st.metric("Adjusted Rand Index", f"{ari:.4f}")
