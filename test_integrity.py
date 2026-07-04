import json
import joblib
import pandas as pd
from features import extract_integrity_features, INTEGRITY_FEATURE_NAMES

model = joblib.load("models/integrity_model.pkl")
with open("models/config.json") as f:
    config = json.load(f)

for fname in ["../sample_linux.log", "../sample_attacks.csv", "../corrupt_sample.log", "../malformed_data.csv"]:
    with open(fname) as f:
        content = f.read()
    feats = extract_integrity_features(content, fname)
    X = pd.DataFrame([feats])[INTEGRITY_FEATURE_NAMES]
    proba = model.predict_proba(X)[0]
    pass_idx = list(model.classes_).index(1) if 1 in model.classes_ else 1
    print(f"{fname}: PASS proba={proba[pass_idx]:.4f}")
