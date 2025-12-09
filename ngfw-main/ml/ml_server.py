"""
AI‑NGFW ML Server (improved)
----------------------------

Exposes:
  POST /score
      Input JSON (from gateway):
        {
          "method": "GET",
          "path": "/admin/secret",
          "role": "guest",
          "userId": "...",
          "userAgent": "...",
          "risk_rule": 0.6,
          "tls_version": "TLSv1.2",
          "tls_cipher": "TLS_AES_256_GCM_SHA384",
          "ja3_bot_score": 0.3,
          "tls_signals_count": 3
        }

      Output JSON:
        {
          "ml_risk": 0.87,
          "ml_label": "high_risk",
          "policy_level": "level_3_block"
        }

  GET /policy/recommend
      Uses statistics of recent /score calls to suggest RBAC / policy rules.

This matches the expectations of the latest gateway code you’re using.
"""

from pathlib import Path
from datetime import datetime

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

app = Flask(__name__)
CORS(app)

print("Loading ML model from:", MODEL_PATH)
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
method_map = bundle["method_map"]
role_map = bundle["role_map"]
endpoint_map = bundle["endpoint_map"]
tls_version_map = bundle["tls_version_map"]
classes = bundle.get("classes", model.classes_)

# Weights to turn softmax probs into a 0–1 risk score
RISK_WEIGHTS = {
    "low": 0.20,
    "medium": 0.55,
    "high": 0.90,
}

# Keep simple stats from recent scoring calls for policy recommendations
recent_stats = {}  # key: f"{role}:{endpoint}" -> dict


def _encode(value: str, mapping: dict) -> int:
  """Encode categorical value using mapping, with graceful fallback."""
  if value in mapping:
    return mapping[value]
  if "__UNK__" in mapping:
    return mapping["__UNK__"]
  # fall back to max index if nothing else
  return max(mapping.values())


def _categorize_endpoint(path: str) -> str:
  """Map full path to one of the synthetic endpoint categories used in training."""
  p = (path or "/").lower()

  if "honeypot" in p:
    return "honeypot"
  if p.startswith("/admin"):
    return "admin"
  if "login" in p:
    # treat explicit SQLi markers as sqli
    if " or 1=1" in p or "union select" in p or "%201=1" in p:
      return "sqli"
    return "login"
  if p.startswith("/profile"):
    return "profile"
  if p.startswith("/info"):
    return "info"
  return "other"


def _update_recent_stats(role: str, endpoint: str, risk: float):
  key = f"{role}:{endpoint}"
  stat = recent_stats.get(key, {"count": 0, "high": 0, "sumRisk": 0.0})
  stat["count"] += 1
  stat["sumRisk"] += float(risk)
  if risk >= 0.75:
    stat["high"] += 1
  recent_stats[key] = stat


@app.route("/health", methods=["GET"])
def health():
  return jsonify(
      {
          "status": "ok",
          "service": "AI-NGFW ML engine",
          "time": datetime.utcnow().isoformat() + "Z",
      }
  )


@app.route("/score", methods=["POST"])
def score():
  data = request.get_json(silent=True) or {}

  method = str(data.get("method", "GET")).upper()
  role = str(data.get("role", "guest")).lower()
  path = str(data.get("path", "/"))

  endpoint = _categorize_endpoint(path)

  rule_risk = float(data.get("risk_rule", 0.0))

  tls_version = str(
      data.get("tls_version")
      or data.get("tlsProtocol")
      or "unknown"
  )

  tls_cipher = str(
      data.get("tls_cipher")
      or data.get("cipherSuite")
      or ""
  ).upper()

  weak_cipher = int(
      any(
          bad in tls_cipher
          for bad in ["RC4", "3DES", "DES", "MD5", "NULL", "EXPORT"]
      )
  )

  ja3_bot_score = float(data.get("ja3_bot_score", 0.0))
  tls_signals_count = int(data.get("tls_signals_count", 0))

  # Encode to numeric features
  x_vec = np.array(
      [
          _encode(method, method_map),
          _encode(role, role_map),
          _encode(endpoint, endpoint_map),
          float(rule_risk),
          _encode(tls_version, tls_version_map),
          int(weak_cipher),
          float(ja3_bot_score),
          int(tls_signals_count),
      ],
      dtype=float,
  ).reshape(1, -1)

  proba = model.predict_proba(x_vec)[0]
  pred_label_raw = str(model.predict(x_vec)[0])

  # Convert proba distribution -> risk score
  risk_score = 0.0
  for cls_name, p in zip(classes, proba):
    cls_name = str(cls_name)
    if "high" in cls_name:
      weight = RISK_WEIGHTS["high"]
    elif "medium" in cls_name:
      weight = RISK_WEIGHTS["medium"]
    else:
      weight = RISK_WEIGHTS["low"]
    risk_score += weight * float(p)

  risk_score = float(max(0.0, min(1.0, risk_score)))

  # Map label to NGFW-style strings + policy level
  if "high" in pred_label_raw:
    ml_label = "high_risk"
    policy_level = "level_3_block"
  elif "medium" in pred_label_raw:
    ml_label = "medium_risk"
    policy_level = "level_2_restrict"
  else:
    ml_label = "low_risk"
    policy_level = "level_1_allow"

  _update_recent_stats(role, endpoint, risk_score)

  return jsonify(
      {
          "ml_risk": risk_score,
          "ml_label": ml_label,
          "policy_level": policy_level,
      }
  )


@app.route("/policy/recommend", methods=["GET"])
def policy_recommend():
  """
  Simple automatic policy recommendations based on recent /score traffic:

    - If a (role, endpoint) pair has high avg risk or many high events,
      we suggest restrictive / block rules.

  The gateway simply displays this output; human can apply via RBAC UI.
  """
  rules = []
  now = datetime.utcnow().isoformat() + "Z"

  for key, stat in recent_stats.items():
    role, endpoint = key.split(":", 1)
    count = stat["count"]
    if count < 5:
      # need enough samples to say anything
      continue

    avg_risk = stat["sumRisk"] / float(count)
    high_ratio = stat["high"] / float(count)

    if avg_risk >= 0.75 or high_ratio >= 0.5:
      suggested_action = "block"
      policy_level = "level_3_block"
    elif avg_risk >= 0.5 or high_ratio >= 0.3:
      suggested_action = "restrict"
      policy_level = "level_2_restrict"
    else:
      suggested_action = "monitor"
      policy_level = "level_1_allow"

    # Rough path prefix hint based on endpoint class
    path_prefix_map = {
        "info": "/info",
        "profile": "/profile",
        "admin": "/admin",
        "honeypot": "/honeypot",
        "login": "/login",
        "sqli": "/login",
        "other": "/*",
    }
    path_prefix = path_prefix_map.get(endpoint, "/*")

    rules.append(
        {
            "role": role,
            "endpoint": endpoint,
            "pathPrefix": path_prefix,
            "suggestedAction": suggested_action,
            "policyLevel": policy_level,
            "avgRisk": avg_risk,
            "highEventRatio": high_ratio,
            "samples": count,
        }
    )

  return jsonify({"generatedAt": now, "rules": rules})


if __name__ == "__main__":
  # Bind on all interfaces so gateway (and only gateway) can call us.
  app.run(host="0.0.0.0", port=5000, debug=False)
