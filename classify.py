import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_PROC = os.path.join(os.path.dirname(__file__), "..", "data", "processed_emails.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS   = os.path.join(os.path.dirname(__file__), "..", "reports")

def main():
    df = pd.read_csv(DATA_PROC)
    # We'll try to predict 'category' using TF-IDF over subject+body text.
    # Optionally drop the 'other' bucket for a clearer supervised task.
    has_label = df["category"] != "other"
    df_train = df[has_label].copy()
    if len(df_train) < 5:
        print("Warning: very few labeled rows after rule-based labeling. Training on full dataset including 'other'.")
        df_train = df.copy()

    X = df_train["text"].fillna("")
    y = df_train["category"].fillna("other")

    # Train/test split (stratify if possible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=1)),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    # Reports
    ensure = os.makedirs
    ensure(MODEL_DIR, exist_ok=True)
    ensure(REPORTS, exist_ok=True)

    report_txt = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    with open(os.path.join(REPORTS, "classification_report.txt"), "w") as f:
        f.write(report_txt + "\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n")

    # Save model
    model_path = os.path.join(MODEL_DIR, "email_category_model.joblib")
    joblib.dump(pipe, model_path)

    # Predict on full dataset for a preview
    df["pred_category"] = pipe.predict(df["text"].fillna(""))
    df.to_csv(os.path.join(REPORTS, "predictions.csv"), index=False)

    print("=== Evaluation ===")
    print(report_txt)
    print("Confusion Matrix:")
    print(cm)
    print(f"Saved model to {model_path}")
    print(f"Saved predictions to reports/predictions.csv")

if __name__ == "__main__":
    main()
