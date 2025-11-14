import os
import io
import joblib
import pandas as pd
import streamlit as st

# Import training utilities so the app can trigger training if needed
try:
    from train import (
        read_dataset,
        build_pipeline,
        train_and_evaluate,
        DEFAULT_DATA_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_METRICS_PATH,
    )
except Exception:
    # Fallback defaults if import fails
    DEFAULT_DATA_PATH = os.path.join("data", "sms_spam.csv")
    DEFAULT_MODEL_PATH = os.path.join("models", "sms_spam_pipeline.joblib")
    DEFAULT_METRICS_PATH = os.path.join("models", "metrics.txt")

# Streamlit setup
st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱", layout="centered")
st.title("📱 SMS Spam Classifier")
st.write(
    "Classify SMS messages as spam or ham using a scikit-learn pipeline (TF-IDF + Logistic Regression)."
)

# Paths
MODEL_PATH = DEFAULT_MODEL_PATH
METRICS_PATH = DEFAULT_METRICS_PATH
DATA_PATH = DEFAULT_DATA_PATH


# Load model safely
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    if not os.path.exists(path):
        return None
    try:
        # ✅ Directly load the full pipeline
        model = joblib.load(path)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None


def ensure_model():
    model = load_model(MODEL_PATH)
    if model is None:
        st.warning(
            "No trained model found. Click 'Train Model' below or run `python train.py` in your terminal."
        )
    return model


# Sidebar – Train model button
with st.sidebar:
    st.header("Model")
    if st.button("Train Model", type="primary"):
        with st.spinner("Training model, please wait..."):
            try:
                from train import read_dataset, train_and_evaluate
            except Exception as e:
                st.error(f"Could not import training functions: {e}")
            else:
                try:
                    if not os.path.exists(DATA_PATH):
                        st.info(
                            "Dataset not found at data/sms_spam.csv. Using sample dataset for quick training."
                        )
                        # Sample fallback dataset
                        sample = pd.DataFrame(
                            {
                                "label": ["ham", "spam", "ham", "spam", "ham"],
                                "message": [
                                    "Hey are we still on for lunch?",
                                    "You have WON a prize! Text WIN to 12345 now!",
                                    "I'll call you later tonight.",
                                    "Congratulations! Claim your FREE vacation now!!!",
                                    "Can you send me the report by today?",
                                ],
                            }
                        )
                        df = sample
                    else:
                        df = read_dataset(DATA_PATH)
                    _, metrics_txt = train_and_evaluate(df, MODEL_PATH, METRICS_PATH)
                    st.success("Training complete. Model and metrics saved to 'models/' directory.")
                    with st.expander("Show training metrics"):
                        st.code(metrics_txt)
                except Exception as e:
                    st.error(f"Training failed: {e}")

    st.divider()
    st.caption("Model file: " + MODEL_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_text = f.read()
        with st.expander("View last training metrics"):
            st.code(metrics_text)
    else:
        st.caption("No metrics found yet.")


# Single message prediction
st.subheader("Single Message Prediction")
user_text = st.text_area(
    "Enter an SMS message",
    height=120,
    placeholder="e.g., Congratulations! You won a free ticket. Call now."
)

if st.button("Predict"):
    model = ensure_model()
    if model is not None:
        try:
            # ✅ Predict directly from pipeline
            pred = model.predict([user_text])[0]

            proba = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([user_text])[0]
                if "spam" in model.classes_:
                    proba = probs[list(model.classes_).index("spam")]

            if pred == "spam":
                st.error(f"Prediction: SPAM" + (f" (p={proba:.3f})" if proba is not None else ""))
            else:
                st.success(f"Prediction: HAM" + (f" (p(spam)={proba:.3f})" if proba is not None else ""))
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.stop()


# Batch prediction for CSV
st.divider()
st.subheader("Batch Prediction (CSV)")
st.caption("Upload a CSV with a 'message' column. Optional columns will be preserved.")
file = st.file_uploader("Choose CSV file", type=["csv"])
if file is not None:
    try:
        df_in = pd.read_csv(file)
        # Find message column
        col_map = {c.lower(): c for c in df_in.columns}
        if "message" not in col_map:
            for cand in ["text", "sms", "v2"]:
                if cand in col_map:
                    df_in = df_in.rename(columns={col_map[cand]: "message"})
                    break
            else:
                st.error("Could not find a 'message' column in the CSV.")
                st.stop()
        else:
            df_in = df_in.rename(columns={col_map["message"]: "message"})

        st.write("Preview:")
        st.dataframe(df_in.head())

        model = ensure_model()
        if model is not None and st.button("Run Batch Prediction"):
            preds = model.predict(df_in["message"].astype(str).fillna(""))
            out = df_in.copy()
            out["prediction"] = preds
            st.success("Predictions complete.")
            st.dataframe(out.head())

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="sms_predictions.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.error(f"Failed to read/process CSV: {e}")

st.divider()
st.caption("Tip: For best accuracy, train on the Kaggle 'SMS Spam Collection' dataset and then use this app to predict.")
