# Publish the app (free)

The app runs locally with `streamlit run app.py`. To give it a public link that works on a phone, use one of the two free hosts below. Both need an account; neither costs anything.

## Option A - Hugging Face Space (about 3 minutes)

1. Sign in at https://huggingface.co (Google sign-in works).
2. Settings -> Access Tokens -> New token, type **write**, copy it.
3. From this folder:

```bash
pip install huggingface_hub
python scripts/prepare_hf_space.py                 # builds deploy/huggingface
HF_TOKEN=hf_xxx python scripts/deploy_hf_space.py  # creates the Space and uploads
```

The command prints the live URL: `https://huggingface.co/spaces/<account>/readmission-prediction`.
A public Space can be opened by anyone with the link, which is what a discussion needs.

## Option B - Streamlit Community Cloud

1. Push this project to a **public** GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub, click *New app*, pick the repo,
   set the main file to `app.py`.
3. The app builds from `requirements.txt` and the diabetes readmission data loads by default.

## What the deployed app needs

`app.py`, `src/`, `data/uci_ckd.csv`, `models/best_model.joblib` and `requirements.txt`.
`deploy/huggingface/` already contains exactly those files; `scripts/prepare_hf_space.py`
rebuilds it from the source tree at any time.
