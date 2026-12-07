# Isolated footing design app (Streamlit)

## Run on your own computer
1. Install Python 3.11 or newer (python.org). Tick "Add Python to PATH".
2. Open a terminal in this folder (`streamlit_app`).
3. `pip install -r requirements.txt`
4. `streamlit run app.py` - the app opens in your browser at http://localhost:8501

## Put it online (Streamlit Community Cloud, free)
1. Create a GitHub account (github.com) if you do not have one.
2. Create a new repository, for example `footing-design-app` (Public is easiest).
3. Upload the CONTENTS of this folder: `app.py`, `analytical_model.py`, `factors.json`,
   `requirements.txt`, `README.md` and the `models` folder with all `.joblib` files
   (GitHub website: "Add file" > "Upload files", drag them in, "Commit changes").
4. Go to share.streamlit.io and sign in with GitHub.
5. "Create app" > choose the repository, branch `main`, main file `app.py`. Open "Advanced settings" and pick Python 3.12 or 3.13 (the models were saved with scikit-learn 1.9.1 and XGBoost 3.4.1, pinned in requirements.txt) > "Deploy".
6. The first start takes 3-5 minutes while the packages install. Then you get a public link (https://....streamlit.app) for the report and viva.

## After new ELPLA cases
In the `endsem` folder run `python run_all.py`. It rebuilds the factors, the dataset and the
models and copies them into this folder. Upload the changed files to GitHub again; the online
app updates automatically.

## Project report (tab 8)
The app shows the report from `static/Final_Report.pdf` (View and Download buttons in
"Method & disclaimer" tab). To use your final report, replace that file with your own PDF and
keep the same file name. `.streamlit/config.toml` has `enableStaticServing = true`, which the
View button needs.
