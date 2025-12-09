"""
AI‑NGFW ML Training Script (improved)
------------------------------------

This script generates a larger, richer synthetic dataset that matches
the features the gateway sends:

  - method
  - role
  - path (we map to endpoint type: /info, /admin/secret, honeypot, SQLi, etc.)
  - rule_risk (from rule engine)
  - tls_version
  - weak_cipher flag
  - ja3_bot_score
  - tls_signals_count

Labels:
  - "low"    => benign / allowed
  - "medium" => suspicious but not definitely malicious
  - "high"   => malicious / should be blocked

We train a RandomForest and save:
  - dataset.csv   (for inspection / demo)
  - model.joblib  (bundle: model + encoding maps)
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

METHODS = ["GET", "POST", "PUT", "DELETE"]
ROLES = ["guest", "user", "admin"]
ENDPOINTS = ["info", "profile", "admin", "honeypot", "login", "sqli", "other"]
TLS_VERSIONS = ["TLSv1.3", "TLSv1.2", "TLSv1.1", "TLSv1", "unknown"]


def _sample_endpoint():
  # heavier weight on normal paths, but include enough attacks
  return np.random.choice(
      ENDPOINTS,
      p=[0.35, 0.25, 0.10, 0.05, 0.10, 0.05, 0.10]
  )


def _sample_tls_version():
  return np.random.choice(
      TLS_VERSIONS,
      p=[0.50, 0.30, 0.05, 0.05, 0.10]
  )


def generate_single_sample():
  """Generate one synthetic training row."""

  endpoint = _sample_endpoint()
  role = np.random.choice(ROLES, p=[0.5, 0.35, 0.15])  # more guests/users
  method = np.random.choice(METHODS, p=[0.7, 0.2, 0.05, 0.05])
  tls_version = _sample_tls_version()

  # Baseline rule_risk & TLS / JA3 attributes depending on endpoint + role
  if endpoint == "info":
    base_rule = np.random.uniform(0.0, 0.15)
    ja3_bot = np.random.uniform(0.0, 0.15)
    tls_signals = np.random.randint(0, 2)
    weak_cipher = 0

  elif endpoint == "profile":
    base_rule = np.random.uniform(0.05, 0.25)
    ja3_bot = np.random.uniform(0.0, 0.20)
    tls_signals = np.random.randint(1, 3)
    weak_cipher = 0

  elif endpoint == "admin":
    if role == "admin":
      base_rule = np.random.uniform(0.2, 0.45)
      ja3_bot = np.random.uniform(0.0, 0.25)
      tls_signals = np.random.randint(1, 3)
      weak_cipher = 0
    else:
      base_rule = np.random.uniform(0.6, 0.9)
      ja3_bot = np.random.uniform(0.3, 0.7)
      tls_signals = np.random.randint(2, 5)
      weak_cipher = np.random.choice([0, 1], p=[0.7, 0.3])

  elif endpoint == "honeypot":
    base_rule = np.random.uniform(0.8, 1.0)
    ja3_bot = np.random.uniform(0.4, 0.9)
    tls_signals = np.random.randint(3, 7)
    weak_cipher = np.random.choice([0, 1], p=[0.5, 0.5])

  elif endpoint == "login":
    base_rule = np.random.uniform(0.15, 0.35)
    ja3_bot = np.random.uniform(0.0, 0.25)
    tls_signals = np.random.randint(1, 3)
    weak_cipher = 0

  elif endpoint == "sqli":
    base_rule = np.random.uniform(0.7, 1.0)
    ja3_bot = np.random.uniform(0.4, 0.9)
    tls_signals = np.random.randint(3, 7)
    weak_cipher = np.random.choice([0, 1], p=[0.6, 0.4])

  else:  # "other"
    base_rule = np.random.uniform(0.05, 0.4)
    ja3_bot = np.random.uniform(0.0, 0.4)
    tls_signals = np.random.randint(0, 4)
    weak_cipher = np.random.choice([0, 1], p=[0.7, 0.3])

  # TLS version effect
  tls_penalty = 0.0
  if tls_version in ("TLSv1", "TLSv1.1"):
    tls_penalty += 0.15
  if weak_cipher:
    tls_penalty += 0.15

  # Combine into "true" underlying risk and add noise
  true_risk = base_rule + tls_penalty + 0.15 * ja3_bot
  true_risk += np.random.normal(0.0, 0.05)
  true_risk = float(np.clip(true_risk, 0.0, 1.0))

  # Class label thresholds
  if true_risk >= 0.75:
    label = "high"
  elif true_risk >= 0.45:
    label = "medium"
  else:
    label = "low"

  # For dataset readability we also store an example path string.
  if endpoint == "info":
    path = "/info"
  elif endpoint == "profile":
    path = "/profile"
  elif endpoint == "admin":
    path = "/admin/secret"
  elif endpoint == "honeypot":
    path = "/honeypot/db-export"
  elif endpoint == "login":
    path = "/login"
  elif endpoint == "sqli":
    path = "/login?user=admin'%20OR%201=1--"
  else:
    path = "/misc/resource"

  return {
      "method": method,
      "role": role,
      "endpoint": endpoint,
      "path": path,
      "rule_risk": float(base_rule),
      "tls_version": tls_version,
      "weak_cipher": int(weak_cipher),
      "ja3_bot_score": float(ja3_bot),
      "tls_signals_count": int(tls_signals),
      "true_risk": true_risk,
      "label": label,
  }


def generate_dataset(n_samples: int = 30000) -> pd.DataFrame:
  rows = [generate_single_sample() for _ in range(n_samples)]
  df = pd.DataFrame(rows)
  return df


def encode_features(df: pd.DataFrame):
  """
  Convert categorical strings into integers for the model.
  We also return the mapping dictionaries so ml_server can reuse them.
  """
  # Add explicit __UNK__ for safety at inference time
  method_values = METHODS + ["__UNK__"]
  role_values = ROLES + ["__UNK__"]
  endpoint_values = ENDPOINTS + ["__UNK__"]
  tls_values = TLS_VERSIONS + ["__UNK__"]

  method_map = {v: i for i, v in enumerate(method_values)}
  role_map = {v: i for i, v in enumerate(role_values)}
  endpoint_map = {v: i for i, v in enumerate(endpoint_values)}
  tls_map = {v: i for i, v in enumerate(tls_values)}

  X = pd.DataFrame(
      {
          "method_id": df["method"].map(method_map),
          "role_id": df["role"].map(role_map),
          "endpoint_id": df["endpoint"].map(endpoint_map),
          "rule_risk": df["rule_risk"].astype(float),
          "tls_version_id": df["tls_version"].map(tls_map),
          "weak_cipher": df["weak_cipher"].astype(int),
          "ja3_bot_score": df["ja3_bot_score"].astype(float),
          "tls_signals_count": df["tls_signals_count"].astype(int),
      }
  )

  y = df["label"].astype(str)

  meta = {
      "method_map": method_map,
      "role_map": role_map,
      "endpoint_map": endpoint_map,
      "tls_version_map": tls_map,
  }

  return X, y, meta


def main():
  print("=== Generating synthetic dataset for AI‑NGFW ML engine ===")
  df = generate_dataset(30000)
  print("Dataset shape:", df.shape)
  print(df["label"].value_counts())

  print(f"Writing dataset to {DATA_PATH}")
  df.to_csv(DATA_PATH, index=False)

  print("Encoding features...")
  X, y, meta = encode_features(df)

  X_train, X_test, y_train, y_test = train_test_split(
      X,
      y,
      test_size=0.2,
      stratify=y,
      random_state=RANDOM_SEED,
  )

  print("Training RandomForestClassifier...")
  clf = RandomForestClassifier(
      n_estimators=250,
      max_depth=10,
      random_state=RANDOM_SEED,
      n_jobs=-1,
  )
  clf.fit(X_train, y_train)

  print("Evaluating on hold‑out set...")
  y_pred = clf.predict(X_test)
  print(confusion_matrix(y_test, y_pred))
  print(classification_report(y_test, y_pred, digits=3))

  bundle = {
      "model": clf,
      "method_map": meta["method_map"],
      "role_map": meta["role_map"],
      "endpoint_map": meta["endpoint_map"],
      "tls_version_map": meta["tls_version_map"],
      "classes": clf.classes_.tolist(),
  }

  print(f"Saving model bundle to {MODEL_PATH}")
  joblib.dump(bundle, MODEL_PATH)
  print("Done.")


if __name__ == "__main__":
  main()
