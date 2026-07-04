#!/usr/bin/env python3
"""Train integrity and threat ML models on LogForX sample datasets."""
import json
import os
from pathlib import Path

# pyrefly: ignore [missing-import]
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from features import (
    INTEGRITY_FEATURE_NAMES,
    THREAT_LABELS,
    THREAT_DISPLAY,
    THREAT_MITRE,
    THREAT_SEVERITY,
    WINDOW_FEATURE_NAMES,
    extract_integrity_features,
    extract_window_features,
    label_events_from_text,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

PASS_FILES = [
    "sample_linux.log",
    "sample_attacks.csv",
    "brute_force_login.csv",
    "ddos_traffic.csv",
    "sample_evidence.json",
]
FAIL_FILES = [
    "corrupt_sample.log",
    "malformed_data.csv",
    "alert_dump.log",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _synthetic_pass_samples() -> list[tuple[str, str, int]]:
    """Generate benign log/csv/json samples."""
    samples = []
    samples.append(("normal_auth.log", "\n".join([
        "Jul 4 10:00:01 host sshd[1]: Accepted password for admin from 192.168.1.10",
        "Jul 4 10:05:01 host sudo: admin : TTY=pts/0 ; USER=root ; COMMAND=/usr/bin/apt update",
        "Jul 4 10:10:01 host kernel: routine system check completed",
    ] * 5), 1))
    samples.append(("normal_web.csv", "timestamp,source_ip,event_type,severity\n" + "\n".join([
        f"2026-07-04 10:{i:02d}:00,192.168.1.{i%5+1},page_view,low" for i in range(20)
    ]), 1))
    samples.append(("normal.json", json.dumps([
        {"eventType": "Login", "severity": "Low", "username": "user1", "ipAddress": "10.0.0.1",
         "action": "Successful Login", "details": "Normal session opened."},
        {"eventType": "System", "severity": "Low", "username": "system", "ipAddress": "127.0.0.1",
         "action": "Health Check", "details": "All services operational."},
    ]), 1))
    return samples


def _synthetic_fail_samples() -> list[tuple[str, str, int]]:
    samples = []
    samples.append(("bad_rtf.log", "{\\rtf1\\ansi corrupt binary data", 0))
    samples.append(("bad_csv.csv", "timestamp,ip\nINVALID_DATE,999.999.999.999\n???,truncated\n", 0))
    samples.append(("bad_json.json", '{"broken": true, missing bracket', 0))
    samples.append(("alert_dump2.log", "] ALERT\nCategory: Brute Force\nMITRE ATT&CK: T1110\n", 0))
    samples.append(("invalid_paths.csv", "timestamp,host,process_name,file_path,event_type,severity\n2026-07-04 15:00:00,PC-01,invoice.exe,C:\\Downloads\\invoice.exe,execution,critical\n2026-07-04 15:00:10,PC-01,powershell.exe,C:\\Windows\\System32,script_execution,high\n2026-07-04 15:00:20,PC-01,payload.exe,C:\\Temp\\payload.exe,persistence,critical\n", 0))
    return samples


def train_integrity() -> dict:
    rows, labels = [], []
    for fname in PASS_FILES:
        p = ROOT / fname
        if p.exists():
            rows.append(extract_integrity_features(_read(p), fname))
            labels.append(1)
    for fname in FAIL_FILES:
        p = ROOT / fname
        if p.exists():
            rows.append(extract_integrity_features(_read(p), fname))
            labels.append(0)
    for fname, content, label in _synthetic_pass_samples() + _synthetic_fail_samples():
        rows.append(extract_integrity_features(content, fname))
        labels.append(label)

    X = pd.DataFrame(rows)[INTEGRITY_FEATURE_NAMES]
    y = np.array(labels)
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight="balanced")
    clf.fit(X, y)
    joblib.dump(clf, MODEL_DIR / "integrity_model.pkl")

    preds = clf.predict(X)
    acc = (preds == y).mean()
    config = {
        "feature_names": INTEGRITY_FEATURE_NAMES,
        "pass_threshold": 0.5,
        "train_accuracy": round(float(acc), 4),
        "train_samples": len(y),
    }
    return config


def _events_from_csv_content(content: str) -> list[dict]:
    lines = [l.strip() for l in content.split("\n") if l.strip()]
    if len(lines) < 2:
        return []
    headers = [h.strip().lower() for h in lines[0].split(",")]
    events = []
    for row in lines[1:]:
        parts = row.split(",")
        ev = {}
        for i, h in enumerate(headers):
            if i < len(parts):
                ev[h.replace(" ", "_")] = parts[i].strip()
        ev["action"] = ev.get("event_type", ev.get("action", ""))
        ev["payloadDetails"] = row
        ev["ipAddress"] = ev.get("source_ip", ev.get("ip", "0.0.0.0"))
        ev["username"] = ev.get("username", "N/A")
        if "requests_per_second" in ev:
            ev["requests_per_second"] = ev["requests_per_second"]
        events.append(ev)
    return events


def _events_from_log_content(content: str) -> list[dict]:
    events = []
    for line in content.split("\n"):
        if not line.strip():
            continue
        events.append({
            "action": line,
            "payloadDetails": line,
            "ipAddress": "0.0.0.0",
            "username": "system",
            "eventType": "Log",
        })
    return events


def _events_from_json_content(content: str) -> list[dict]:
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return [{
                "action": d.get("action", ""),
                "payloadDetails": d.get("details", d.get("payload_details", "")),
                "ipAddress": d.get("ipAddress", "0.0.0.0"),
                "username": d.get("username", "N/A"),
                "eventType": d.get("eventType", ""),
                "severity": d.get("severity", "Low"),
            } for d in data]
    except json.JSONDecodeError:
        pass
    return []


def _load_training_batches() -> list[tuple[list[dict], dict[str, int]]]:
    batches = []
    mapping = {
        "sample_linux.log": _events_from_log_content,
        "sample_attacks.csv": _events_from_csv_content,
        "brute_force_login.csv": _events_from_csv_content,
        "ddos_traffic.csv": _events_from_csv_content,
        "sample_evidence.json": _events_from_json_content,
    }
    for fname, loader in mapping.items():
        p = ROOT / fname
        if p.exists():
            content = _read(p)
            events = loader(content)
            labels = label_events_from_text(content)
            batches.append((events, labels))

    # Synthetic threat batches
    batches.append((_events_from_csv_content(
        "timestamp,source_ip,username,event_type,status,severity\n" +
        "\n".join([f"2026-07-04 09:10:{i:02d},10.0.0.1,user,login_attempt,failed,medium" for i in range(10)])
    ), {"bruteforce": 1, "ddos": 0, "dos": 0, "port_scan": 0, "spyware": 0, "adware": 0,
        "phishing": 0, "malware_execution": 0, "unauthorized_access": 0}))

    batches.append((_events_from_csv_content(
        "timestamp,source_ip,target_ip,requests_per_second,event_type\n" +
        "\n".join([f"2026-07-04 10:00:{i:02d},103.21.12.{i},10.0.0.5,{4000+i*200},traffic_spike" for i in range(8)])
    ), {"bruteforce": 0, "ddos": 1, "dos": 0, "port_scan": 0, "spyware": 0, "adware": 0,
        "phishing": 0, "malware_execution": 0, "unauthorized_access": 0}))

    benign = _events_from_log_content("\n".join([
        "Jul 4 10:00:01 host sshd: Accepted password for admin from 192.168.1.10",
        "Jul 4 10:01:01 host cron: daily backup completed successfully",
    ] * 5))
    batches.append((benign, {k: 0 for k in THREAT_LABELS}))

    return batches


def train_threats() -> dict:
    batches = _load_training_batches()
    window_rows, text_rows, label_rows = [], [], []

    for events, labels in batches:
        wf = extract_window_features(events)
        window_rows.append([wf[k] for k in WINDOW_FEATURE_NAMES])
        text = " ".join(
            f"{e.get('action','')} {e.get('payloadDetails','')}" for e in events
        )
        text_rows.append(text)
        label_rows.append([labels.get(k, 0) for k in THREAT_LABELS])

    X_window = np.array(window_rows)
    y = np.array(label_rows)

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words="english")
    X_text = vectorizer.fit_transform(text_rows).toarray()
    X = np.hstack([X_window, X_text])

    clf = MultiOutputClassifier(
        RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42, class_weight="balanced")
    )
    clf.fit(X, y)
    joblib.dump(clf, MODEL_DIR / "threat_model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "threat_vectorizer.pkl")

    meta = {
        "window_feature_names": WINDOW_FEATURE_NAMES,
        "threat_labels": THREAT_LABELS,
        "threat_display": THREAT_DISPLAY,
        "threat_severity": THREAT_SEVERITY,
        "threat_mitre": THREAT_MITRE,
        "confidence_threshold": 0.35,
        "behavioral_thresholds": {
            "bruteforce_failed_logins": 3,
            "ddos_rps": 3000,
            "dos_rps": 1500,
            "port_scan_unique_ports": 2,
        },
        "train_batches": len(batches),
        "text_features": X_text.shape[1],
    }
    return meta


def main():
    print("Training integrity model...")
    integrity_cfg = train_integrity()
    print(f"  Integrity train accuracy: {integrity_cfg['train_accuracy']}")

    print("Training threat model...")
    threat_cfg = train_threats()
    print(f"  Threat train batches: {threat_cfg['train_batches']}")

    config = {"integrity": integrity_cfg, "threat": threat_cfg}
    config_path = MODEL_DIR / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    print(f"Models saved to {MODEL_DIR}")

    # Copy config to Java resources for embedded fallback
    java_resources = ROOT / "backend" / "src" / "main" / "resources" / "ml"
    java_resources.mkdir(parents=True, exist_ok=True)
    (java_resources / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Config copied to {java_resources}")


if __name__ == "__main__":
    main()
