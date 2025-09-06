import os
import re
from datetime import datetime

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def to_datetime_safe(s):
    try:
        return datetime.fromisoformat(s)
    except Exception:
        # Fallback: try common formats
        fmts = ["%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%Y/%m/%d %H:%M:%S"]
        for f in fmts:
            try:
                return datetime.strptime(s, f)
            except Exception:
                pass
    return None

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    # remove email addresses and urls
    s = re.sub(r"[\w\.-]+@[\w\.-]+", " ", s)
    s = re.sub(r"http[s]?://\S+", " ", s)
    # remove non-alphanumeric except spaces
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def contains_any(text: str, keywords):
    t = text.lower()
    return any(k.lower() in t for k in keywords)

def infer_category(subject: str, body: str) -> str:
    text = f"{subject} {body}".lower()
    rules = [
        ("billing",      ["billing", "invoice", "charged", "charge", "payment", "pricing", "refund"]),
        ("subscription", ["subscription", "plan", "upgrade", "downgrade", "renew", "cancel"]),
        ("account",      ["login", "log in", "sign in", "password", "reset", "verification", "verify", "account"]),
        ("api",          ["api", "integration", "webhook", "endpoint", "token", "rate limit"]),
        ("access",       ["access blocked", "blocked", "suspended", "locked", "lockout"]),
    ]
    for label, keys in rules:
        if contains_any(text, keys):
            return label
    return "other"

def infer_urgency(subject: str, body: str) -> str:
    text = f"{subject} {body}".lower()
    urgent_markers = ["urgent", "immediate", "asap", "cannot log", "blocked", "down", "critical", "failed", "error"]
    score = sum(1 for k in urgent_markers if k in text)
    return "High" if score > 0 or "!" in subject else "Normal"
