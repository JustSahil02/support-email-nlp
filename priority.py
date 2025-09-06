import os
import pandas as pd
from utils import infer_urgency

DATA_IN  = os.path.join(os.path.dirname(__file__), "..", "data", "Sample_Support_Emails_Dataset.csv")
DATA_OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "priority_labeled.csv")

def main():
    df = pd.read_csv(DATA_IN)
    df["priority"] = df.apply(lambda r: infer_urgency(r["subject"], r["body"]), axis=1)
    df.to_csv(DATA_OUT, index=False)
    print(f"Wrote priority labels -> {DATA_OUT}")

if __name__ == "__main__":
    main()
