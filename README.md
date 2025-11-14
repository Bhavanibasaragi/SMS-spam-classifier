# SMS Spam Classifier (Streamlit + scikit-learn)

A beginner-friendly web app that classifies SMS messages as spam or ham using a simple and strong baseline machine learning pipeline: TF-IDF + Logistic Regression.

- Trains on the popular Kaggle dataset "SMS Spam Collection" (and common variants).
- Provides a Streamlit UI for single-message and batch CSV predictions.
- Ships with a tiny sample dataset for quick testing.

## Project Structure

SMS/
├─ app.py # Streamlit web app
├─ train.py # Training script (reads CSV, trains, evaluates, saves model)
├─ requirements.txt # Python dependencies
├─ README.md # This file
├─ data/
│ └─ sample_sms.csv # Small sample dataset for quick testing
└─ models/ # Will be created after training (model + metrics)

## 1) Setup

1. Create and activate a Python environment (recommended):

Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1

2. Install dependencies:
   pip install -r requirements.txt

## 2) Get the Dataset (Kaggle)

This app expects a CSV with columns like label and message or v1 and v2 (common in the Kaggle/UC Irvine dataset). The training script auto-detects these variants.

Kaggle dataset: SMS Spam Collection Dataset  
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Download the CSV and place it here:
SMS/data/sms_spam.csv

Accepted header variants include:

- label,message
- v1,v2 (where v1 is label and v2 is message)
- category,text,sms, etc.

If you don’t have the dataset yet, you can still try the app with the tiny data/sample_sms.csv by training from the sidebar in the app.

## 3) Train the Model

Option A: Train from the terminal (recommended):

# from inside the SMS/ folder

python train.py --data-path data/sms_spam.csv

This will:

- Train TF-IDF + Logistic Regression
- Save the model to models/sms_spam_pipeline.joblib
- Save metrics to models/metrics.txt

Option B: Train from Streamlit:

- Run the app
- Click “Train Model” in the sidebar
- If sms_spam.csv is missing, it will train on the sample dataset

## 4) Run the Web App

Inside SMS/ folder:
streamlit run app.py

In your browser:

- Enter a single SMS → Predict
- Or upload a CSV with a “message” column → Batch prediction

## 5) Tips & Notes

- The baseline model uses:
  - TfidfVectorizer (unigrams + bigrams)
  - LogisticRegression(class_weight="balanced")
- You can replace the classifier in train.py → build_pipeline()
- After modifying train.py, retrain the model

## Troubleshooting

- “Dataset not found”: place your CSV at data/sms_spam.csv or pass --data-path
- Streamlit cannot find model: train from sidebar or run train.py manually
- pip problems on Windows:
  python -m pip install --upgrade pip

## License

For educational use only.  
Dataset may have its own license terms on Kaggle.
