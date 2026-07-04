"""Feature extraction for integrity and threat ML models."""
import re
import math
from collections import defaultdict
from typing import Any

THREAT_LABELS = [
    "bruteforce",
    "ddos",
    "dos",
    "port_scan",
    "spyware",
    "adware",
    "phishing",
    "malware_execution",
    "unauthorized_access",
]

THREAT_DISPLAY = {
    "bruteforce": "Brute Force Attack",
    "ddos": "DDoS / DoS Attack",
    "dos": "DoS Attack",
    "port_scan": "Port Scanning",
    "spyware": "Spyware / Credential Harvesting",
    "adware": "Adware / PUA Detected",
    "phishing": "Phishing Attack",
    "malware_execution": "Malware Execution",
    "unauthorized_access": "Unauthorized Access Attempt",
}

THREAT_SEVERITY = {
    "bruteforce": "Critical",
    "ddos": "Critical",
    "dos": "Critical",
    "port_scan": "High",
    "spyware": "Critical",
    "adware": "Medium",
    "phishing": "High",
    "malware_execution": "Critical",
    "unauthorized_access": "High",
}

THREAT_MITRE = {
    "bruteforce": "T1110.001 (Brute Force: Password Guessing)",
    "ddos": "T1498 (Network Denial of Service)",
    "dos": "T1499 (Endpoint Denial of Service)",
    "port_scan": "T1046 (Network Service Discovery)",
    "spyware": "T1003 (OS Credential Dumping)",
    "adware": "T1176 (Browser Extensions)",
    "phishing": "T1566 (Phishing)",
    "malware_execution": "T1059 (Command and Scripting Interpreter)",
    "unauthorized_access": "T1078 (Valid Accounts) / T1021 (Remote Services)",
}

IP_RE = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
PORT_RE = re.compile(r"dpt=(\d+)", re.I)
RPS_RE = re.compile(r"requests_per_second[\"']?\s*[:=]\s*(\d+)", re.I)


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = defaultdict(int)
    for c in text:
        freq[c] += 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def extract_integrity_features(content: str, filename: str = "") -> dict[str, float]:
    """Format-agnostic integrity features for PASS/FAIL classification."""
    lower = content.lower()
    lines = [l for l in content.split("\n") if l.strip()]
    line_count = len(lines)
    char_count = len(content)
    printable = sum(1 for c in content if c.isprintable() or c in "\n\r\t")
    printable_ratio = printable / max(char_count, 1)

    invalid_date = sum(1 for l in lines if "invalid_date" in l.lower())
    invalid_ip = sum(1 for l in lines if re.search(r"9{3}\.[0-9.]+", l))
    invalid_val = sum(1 for l in lines if "???" in l)
    header_cols = len(lines[0].split(",")) if lines else 0
    truncated = 0
    if header_cols > 3 and not content.strip().startswith(("{", "[")):
        for l in lines[1:]:
            if l.strip() and len(l.split(",")) <= header_cols // 2:
                truncated += 1

    invalid_path = 0
    if lines:
        headers = [h.strip().lower().replace('"', '') for h in lines[0].split(",")]
        proc_idx = next((i for i, h in enumerate(headers) if "process" in h), -1)
        path_idx = next((i for i, h in enumerate(headers) if "path" in h), -1)
        if proc_idx != -1 and path_idx != -1:
            for l in lines[1:]:
                if not l.strip():
                    continue
                cols = l.split(",")
                if proc_idx < len(cols) and path_idx < len(cols):
                    proc = cols[proc_idx].strip().lower().replace('"', '')
                    path = cols[path_idx].strip().lower().replace('"', '')
                    if "downloads" in path or "temp" in path or (proc.endswith(".exe") and not path.endswith(proc)):
                        invalid_path += 1

    data_rows = max(line_count - 1, 1)
    bad_ratio = (invalid_date + invalid_ip + invalid_val + truncated + invalid_path) / data_rows

    return {
        "has_json": 1.0 if content.strip().startswith(("[", "{")) else 0.0,
        "has_csv_commas": 1.0 if "," in content and "\n" in content else 0.0,
        "invalid_date_ratio": invalid_date / data_rows,
        "invalid_ip_ratio": invalid_ip / data_rows,
        "invalid_value_ratio": invalid_val / data_rows,
        "truncated_ratio": truncated / data_rows,
        "invalid_path_ratio": invalid_path / data_rows,
        "bad_row_ratio": bad_ratio,
        "rtf_marker": 1.0 if "{\\rtf" in lower or "\\fonttbl" in lower else 0.0,
        "corrupt_marker": 1.0 if any(m in lower for m in [
            "corrupt", "checksum mismatch", "signature mismatch", "malformed xml"
        ]) else 0.0,
        "alert_dump_marker": 1.0 if (
            "] alert" in lower and "category" in lower and "mitre" in lower
        ) else 0.0,
        "filename_corrupt": 1.0 if "corrupt" in filename.lower() else 0.0,
        "empty_file": 1.0 if char_count == 0 else 0.0,
    }


INTEGRITY_FEATURE_NAMES = list(extract_integrity_features("test").keys())


def _is_failed_login(event: dict) -> bool:
    text = " ".join([
        str(event.get("action", "")),
        str(event.get("payloadDetails", "")),
        str(event.get("eventType", "")),
        str(event.get("status", "")),
    ]).lower()
    return any(k in text for k in [
        "failed login", "failed password", "invalid user", "authentication failure",
        "login_attempt", "failed ssh", "failed",
    ]) and "success" not in text.split("failed")[0][-20:]


def _extract_rps(event: dict) -> float:
    for field in ("payloadDetails", "action", "eventType"):
        val = str(event.get(field, ""))
        m = RPS_RE.search(val)
        if m:
            return float(m.group(1))
    for key in ("requests_per_second", "requestsPerSecond", "rps"):
        if key in event and event[key]:
            try:
                return float(event[key])
            except (TypeError, ValueError):
                pass
    return 0.0


def extract_window_features(events: list[dict]) -> dict[str, float]:
    """Aggregate behavioral features across an event batch."""
    failed_by_ip: dict[str, int] = defaultdict(int)
    ports_by_ip: dict[str, set] = defaultdict(set)
    rps_by_ip: dict[str, list] = defaultdict(list)
    unique_users_by_ip: dict[str, set] = defaultdict(set)

    text_corpus = []
    for ev in events:
        ip = str(ev.get("ipAddress", "unknown"))
        user = str(ev.get("username", ""))
        action = str(ev.get("action", ""))
        payload = str(ev.get("payloadDetails", ""))
        text_corpus.append(f"{action} {payload}")

        if _is_failed_login(ev):
            failed_by_ip[ip] += 1
            if user and user != "N/A":
                unique_users_by_ip[ip].add(user)

        combined = f"{payload} {action}"
        for m in PORT_RE.finditer(combined):
            ports_by_ip[ip].add(m.group(1))

        rps = _extract_rps(ev)
        if rps > 0:
            rps_by_ip[ip].append(rps)

    max_failed = max(failed_by_ip.values()) if failed_by_ip else 0
    max_ports = max((len(v) for v in ports_by_ip.values()), default=0)
    max_rps = max((max(v) for v in rps_by_ip.values()), default=0.0)
    avg_rps = 0.0
    all_rps = [r for vals in rps_by_ip.values() for r in vals]
    if all_rps:
        avg_rps = sum(all_rps) / len(all_rps)

    full_text = " ".join(text_corpus).lower()
    return {
        "event_count": float(len(events)),
        "max_failed_logins_per_ip": float(max_failed),
        "max_unique_ports_per_ip": float(max_ports),
        "max_requests_per_second": float(max_rps),
        "avg_requests_per_second": float(avg_rps),
        "unique_source_ips": float(len({ev.get("ipAddress") for ev in events})),
        "kw_bruteforce": 1.0 if any(k in full_text for k in ["brute", "failed password", "invalid user"]) else 0.0,
        "kw_ddos": 1.0 if any(k in full_text for k in ["ddos", "flood", "syn flood", "amplification"]) else 0.0,
        "kw_dos": 1.0 if "dos" in full_text or "denial" in full_text else 0.0,
        "kw_portscan": 1.0 if any(k in full_text for k in ["port scan", "nmap", "dpt="]) else 0.0,
        "kw_spyware": 1.0 if any(k in full_text for k in ["spyware", "mimikatz", "keylogger", "lsass"]) else 0.0,
        "kw_adware": 1.0 if any(k in full_text for k in ["adware", "pua", "browser hijack"]) else 0.0,
        "kw_phishing": 1.0 if any(k in full_text for k in ["phishing", "spearphish", "malicious attachment"]) else 0.0,
        "kw_malware": 1.0 if any(k in full_text for k in [
            "malware", "wget http", "curl http", "powershell", "chmod +x", "trojan"
        ]) else 0.0,
        "kw_unauthorized": 1.0 if any(k in full_text for k in [
            "unauthorized", "403 forbidden", "permission denied", "access denied"
        ]) else 0.0,
        "behavioral_bruteforce": 1.0 if max_failed >= 3 else 0.0,
        "behavioral_ddos": 1.0 if max_rps >= 3000 or avg_rps >= 2000 else 0.0,
        "behavioral_dos": 1.0 if max_rps >= 1500 and len(rps_by_ip) <= 2 else 0.0,
        "behavioral_portscan": 1.0 if max_ports >= 2 else 0.0,
    }


WINDOW_FEATURE_NAMES = list(extract_window_features([{}]).keys())


def label_events_from_text(text: str) -> dict[str, int]:
    """Ground-truth label helper for training."""
    t = text.lower()
    return {
        "bruteforce": int(any(k in t for k in ["failed password", "failed login", "login_attempt", "invalid user"]) and "brute" in t or t.count("failed") >= 3),
        "ddos": int(any(k in t for k in ["ddos", "syn flood", "http flood", "amplification", "traffic_spike"]) or "requests_per_second" in t),
        "dos": int("dos attack" in t or ("flood" in t and "ddos" not in t)),
        "port_scan": int(any(k in t for k in ["port scan", "nmap", "dpt=22", "dpt=3306"])),
        "spyware": int(any(k in t for k in ["spyware", "mimikatz", "keylogger", "lsass", "credential dump"])),
        "adware": int(any(k in t for k in ["adware", "pua", "browser hijack"])),
        "phishing": int(any(k in t for k in ["phishing", "spearphish", "malicious attachment", "credential harvest"])),
        "malware_execution": int(any(k in t for k in ["wget http", "curl http", "powershell", "chmod +x", "malware execution", "base64 -d"])),
        "unauthorized_access": int(any(k in t for k in ["unauthorized", "403 forbidden", "permission denied", "access denied"])),
    }
