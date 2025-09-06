# Support Email NLP (Unstop AI Engineer – Coding Assessment)

This repository contains a small, end-to-end NLP project built from a sample support-emails dataset.  
It demonstrates **EDA**, **preprocessing**, **rule-based weak labeling**, a **text classification model** for email category prediction, and **urgency detection**.

## 📁 Project Structure
```
support-email-nlp/
│── data/
│   └── Sample_Support_Emails_Dataset.csv
│── notebooks/
│   └── EDA.ipynb
│── src/
│   ├── preprocess.py
│   ├── classify.py
│   ├── priority.py
│   └── utils.py
│── models/
│── reports/
│   ├── classification_report.txt   # created after training
│   └── predictions.csv             # created after training
│── requirements.txt
│── .gitignore
│── README.md
```

## 🧰 Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## ▶️ How to Run
1) **Preprocess + weak labels**
```bash
python src/preprocess.py
```
This generates `data/processed_emails.csv` with cleaned text + engineered features + weak labels (category, priority).

2) **Train a category classifier**
```bash
python src/classify.py
```
- Trains a TF‑IDF + Logistic Regression model to predict `category` from text.  
- Saves the model to `models/email_category_model.joblib`  
- Writes evaluation to `reports/classification_report.txt` and full predictions to `reports/predictions.csv`

3) **Urgency detection (rule-based)**
```bash
python src/priority.py
```
- Labels each email `High`/`Normal` priority using keyword heuristics.  
- Saves to `reports/priority_labeled.csv`

## 🧪 Notes on Labels
The dataset has no ground-truth class labels. We therefore apply **rule-based weak supervision** to assign provisional categories (`billing`, `subscription`, `account`, `api`, `access`, `other`). The classifier is trained on these weak labels to simulate a production pipeline.

## 📊 EDA
Open `notebooks/EDA.ipynb` to see:
- sender frequencies
- temporal patterns (hour of day, weekday)
- text length distribution
- quick rule-based category/priority preview

## ✅ Requirements
See `requirements.txt` (kept minimal).

## 🔁 Reproducibility
- Random seeds set via `train_test_split(random_state=42)`
- Versions pinned minimally in requirements.

## 🤝 License
MIT
