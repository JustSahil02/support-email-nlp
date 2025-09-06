import os
import pandas as pd
from utils import ensure_dir, to_datetime_safe, clean_text, infer_category, infer_urgency

DATA_IN  = os.path.join(os.path.dirname(__file__), "..", "data", "Sample_Support_Emails_Dataset.csv")
DATA_OUT = os.path.join(os.path.dirname(__file__), "..", "data", "processed_emails.csv")

def preprocess():
    df = pd.read_csv(DATA_IN)
    # Parse dates
    df["sent_dt"] = df["sent_date"].apply(to_datetime_safe)
    # Derive time features
    df["hour"] = df["sent_dt"].dt.hour
    df["weekday"] = df["sent_dt"].dt.day_name()
    df["is_weekend"] = df["weekday"].isin(["Saturday", "Sunday"])
    # Clean text
    df["subject_clean"] = df["subject"].apply(clean_text)
    df["body_clean"] = df["body"].apply(clean_text)
    df["text"] = (df["subject_clean"] + " " + df["body_clean"]).str.strip()
    # Lengths
    df["subject_len"] = df["subject_clean"].str.split().apply(len)
    df["body_len"] = df["body_clean"].str.split().apply(len)
    # Weak labels
    df["category"] = df.apply(lambda r: infer_category(r["subject"], r["body"]), axis=1)
    df["priority"] = df.apply(lambda r: infer_urgency(r["subject"], r["body"]), axis=1)

    # Save
    df.to_csv(DATA_OUT, index=False)
    print(f"Saved processed dataset -> {DATA_OUT} (rows={len(df)})")

if __name__ == "__main__":
    preprocess()
