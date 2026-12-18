# Fingerprint Pattern Classification – Streamlit app

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Dataset is downloaded automatically with kagglehub on first run (needs internet).

## Run in Google Colab
```python
!pip -q install streamlit pyngrok kagglehub scikit-image opencv-python-headless
# upload app.py to Colab first, then:
!streamlit run app.py &>/content/logs.txt &
import time; time.sleep(5)
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_NGROK_TOKEN")   # free token from ngrok.com
print(ngrok.connect(8501))
```

## Deploy (free)
Push `app.py` + `requirements.txt` to GitHub, then deploy on https://share.streamlit.io
