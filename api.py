#!/usr/bin/env python3
"""FastAPI ML inference service for LogForX."""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from features import (
    THREAT_DISPLAY,
    THREAT_LABELS,
    THREAT_MITRE,
    THREAT_SEVERITY,
    WINDOW_FEATURE_NAMES,
    extract_integrity_features,
    extract_window_features,
)

MODEL_DIR = Path(__file__).resolve().parent / "models"
app = FastAPI(title="LogForX ML Service", version="1.0.0")

integrity_model = None
threat_model = None
threat_vectorizer = None
config: dict = {}


def _load_models():
    global integrity_model, threat_model, threat_vectorizer, config
    cfg_path = MODEL_DIR / "config.json"
    if cfg_path.exists():
        config = json.loads(cfg_path.read_text())
    int_path = MODEL_DIR / "integrity_model.pkl"
    thr_path = MODEL_DIR / "threat_model.pkl"
    vec_path = MODEL_DIR / "threat_vectorizer.pkl"
    if int_path.exists():
        integrity_model = joblib.load(int_path)
    if thr_path.exists() and vec_path.exists():
        threat_model = joblib.load(thr_path)
        threat_vectorizer = joblib.load(vec_path)


@app.on_event("startup")
def startup():
    _load_models()


class IntegrityRequest(BaseModel):
    content: str
    filename: str = ""


class EventPayload(BaseModel):
    timestamp: str | None = None
    eventType: str | None = None
    severity: str | None = None
    source: str | None = None
    username: str | None = None
    ipAddress: str | None = None
    action: str | None = None
    payloadDetails: str | None = None
    requests_per_second: float | None = None


class ThreatRequest(BaseModel):
    events: list[EventPayload]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "integrity_model_loaded": integrity_model is not None,
        "threat_model_loaded": threat_model is not None,
    }


@app.post("/predict/integrity")
def predict_integrity(req: IntegrityRequest):
    features = extract_integrity_features(req.content, req.filename)
    feat_vec = np.array([[features[k] for k in config.get("integrity", {}).get(
        "feature_names", list(features.keys())
    )]])

    if integrity_model is not None:
        proba = integrity_model.predict_proba(feat_vec)[0]
        pass_idx = list(integrity_model.classes_).index(1) if 1 in integrity_model.classes_ else 1
        pass_score = float(proba[pass_idx])
        prediction = "PASS" if pass_score >= config.get("integrity", {}).get("pass_threshold", 0.5) else "FAIL"
    else:
        # Behavioral fallback
        fail_signals = (
            features.get("bad_row_ratio", 0) > 0.3
            or features.get("rtf_marker", 0) > 0
            or features.get("corrupt_marker", 0) > 0
            or features.get("alert_dump_marker", 0) > 0
            or features.get("filename_corrupt", 0) > 0
            or features.get("invalid_path_ratio", 0) > 0.3
        )
        pass_score = 0.2 if fail_signals else 0.85
        prediction = "FAIL" if fail_signals else "PASS"

    return {
        "prediction": prediction,
        "passScore": round(pass_score, 4),
        "failScore": round(1 - pass_score, 4),
        "source": "ml" if integrity_model else "fallback",
        "features": {k: round(v, 4) for k, v in features.items()},
    }


@app.post("/predict/threats")
def predict_threats(req: ThreatRequest):
    events = [e.model_dump(exclude_none=True) for e in req.events]
    wf = extract_window_features(events)
    text = " ".join(f"{e.get('action','')} {e.get('payloadDetails','')}" for e in events)

    threshold = config.get("threat", {}).get("confidence_threshold", 0.35)
    detections = []

    if threat_model is not None and threat_vectorizer is not None:
        window_vec = np.array([[wf[k] for k in WINDOW_FEATURE_NAMES]])
        text_vec = threat_vectorizer.transform([text]).toarray()
        X = np.hstack([window_vec, text_vec])
        probas = threat_model.predict_proba(X)

        for i, label in enumerate(THREAT_LABELS):
            est = threat_model.estimators_[i]
            classes = list(est.classes_)
            pos_idx = classes.index(1) if 1 in classes else -1
            conf = float(probas[i][0][pos_idx]) if pos_idx >= 0 else 0.0
            if conf >= threshold:
                detections.append(_build_detection(label, conf, "ml"))
    else:
        detections.extend(_behavioral_fallback(wf, text, threshold))

    return {"detections": detections, "eventCount": len(events), "source": "ml" if threat_model else "fallback"}


def _build_detection(label: str, confidence: float, source: str) -> dict:
    return {
        "threatKey": label,
        "threatType": THREAT_DISPLAY.get(label, label),
        "severity": THREAT_SEVERITY.get(label, "High"),
        "confidence": round(confidence, 4),
        "mitreTechnique": THREAT_MITRE.get(label, ""),
        "description": f"ML engine detected {THREAT_DISPLAY.get(label, label)} with {confidence:.0%} confidence.",
        "detectionSource": source,
    }


def _behavioral_fallback(wf: dict, text: str, threshold: float) -> list[dict]:
    t = text.lower()
    rules = [
        ("bruteforce", wf.get("behavioral_bruteforce", 0) >= 1 or wf.get("max_failed_logins_per_ip", 0) >= 3, 0.82),
        ("ddos", wf.get("behavioral_ddos", 0) >= 1 or "ddos" in t or "traffic_spike" in t, 0.88),
        ("dos", wf.get("behavioral_dos", 0) >= 1, 0.75),
        ("port_scan", wf.get("behavioral_portscan", 0) >= 1 or "nmap" in t, 0.80),
        ("spyware", "mimikatz" in t or "keylogger" in t or "spyware" in t, 0.85),
        ("adware", "adware" in t or "pua" in t, 0.70),
        ("phishing", "phishing" in t or "spearphish" in t, 0.78),
        ("malware_execution", any(k in t for k in ["wget http", "powershell", "chmod +x"]), 0.86),
        ("unauthorized_access", "unauthorized" in t or "403 forbidden" in t, 0.77),
    ]
    out = []
    for label, triggered, conf in rules:
        if triggered and conf >= threshold:
            out.append(_build_detection(label, conf, "behavioral"))
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8090)
