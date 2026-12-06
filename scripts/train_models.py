# scripts/train_models.py

import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# sklearn imports
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)

# tensorflow / keras
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping
except Exception as e:
    tf = None
    print("TensorFlow not available:", e)

# repo helper
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from data_split import stratified_split

# Paths
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/heart_disease_features.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "../reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ----------------
# Utility Functions
# ----------------
def eval_split(model, X, y, is_keras=False):
    """Evaluate a model and return metrics dictionary."""
    if is_keras:
        proba = model.predict(X).ravel()
        if proba.ndim > 1:
            proba = proba[:, 1]
        pred = (proba >= 0.5).astype(int)
    else:
        try:
            proba = model.predict_proba(X)[:, 1]
        except Exception:
            try:
                df = model.decision_function(X)
                proba = 1 / (1 + np.exp(-df))
            except Exception:
                pred = model.predict(X)
                proba = None
        pred = (proba >= 0.5).astype(int) if proba is not None else model.predict(X)

    acc = accuracy_score(y, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y, proba) if proba is not None else np.nan
    except Exception:
        auc = np.nan

    cm = confusion_matrix(y, pred)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc) if not np.isnan(auc) else None,
        "tn": int(cm[0,0]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tp": int(cm[1,1])
    }

def build_nn(input_dim):
    """Build and return a compiled Keras NN model."""
    m = Sequential()
    m.add(Dense(64, activation="relu", input_shape=(input_dim,)))
    m.add(BatchNormalization())
    m.add(Dropout(0.25))
    m.add(Dense(32, activation="relu"))
    m.add(BatchNormalization())
    m.add(Dropout(0.2))
    m.add(Dense(1, activation="sigmoid"))
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m

def build_and_train_models(X_train, X_val, X_test, y_train, y_val, y_test):
    """Train LR, RF, SVM, NN and return list of metrics dicts."""
    results = []

    # Logistic Regression
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=300, random_state=42))
    ])
    lr_calibrated = CalibratedClassifierCV(lr_pipeline, method="sigmoid", cv=5)
    lr_calibrated.fit(X_train, y_train)
    joblib.dump(lr_calibrated, os.path.join(MODELS_DIR, "logreg_calibrated.joblib"))
    for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)]:
        metrics = eval_split(lr_calibrated, X, y)
        metrics.update({"model": "LogisticRegression", "split": name.lower()})
        results.append(metrics)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=1000, min_samples_leaf=5, class_weight="balanced", random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.joblib"))
    for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)]:
        metrics = eval_split(rf, X, y)
        metrics.update({"model": "RandomForest", "split": name.lower()})
        results.append(metrics)

    # SVM
    for kernel in ["rbf", "linear"]:
        svc_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel=kernel, probability=True, class_weight="balanced", random_state=42))
        ])
        svc_calibrated = CalibratedClassifierCV(svc_pipeline, method="sigmoid", cv=5)
        svc_calibrated.fit(X_train, y_train)
        joblib.dump(svc_calibrated, os.path.join(MODELS_DIR, f"svm_{kernel}.joblib"))
        for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)]:
            metrics = eval_split(svc_calibrated, X, y)
            metrics.update({"model": f"SVM_{kernel.upper()}", "split": name.lower()})
            results.append(metrics)

    # Neural Network
    if tf is not None:
        nn = build_nn(X_train.shape[1])
        es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1)
        nn.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=200, batch_size=32, callbacks=[es], verbose=2)
        nn.save(os.path.join(MODELS_DIR, "keras_nn.keras"))
        for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)]:
            metrics = eval_split(nn, X, y, is_keras=True)
            metrics.update({"model": "Keras_NN", "split": name.lower()})
            results.append(metrics)
    else:
        print("Skipping NN training (TensorFlow not available).")

    return results
