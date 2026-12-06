import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from joblib import dump, load
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")

def calibrate_model(model, X_calib, y_calib, method="isotonic"):
    calibrated_model = CalibratedClassifierCV(model, method=method, cv="prefit")
    calibrated_model.fit(X_calib, y_calib)
    return calibrated_model


def risk_categorization(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.7:
        return "Moderate Risk"
    else:
        return "High Risk"


def calculate_risk_score(prob):
    # Example: Weighted risk score system
    return prob * 100  # Simple percentage representation


def confidence_interval(prob, n=1000):
    std = np.sqrt(prob * (1 - prob) / n)
    lower = max(0, prob - 1.96 * std)
    upper = min(1, prob + 1.96 * std)
    return lower, upper


def explanation(prob):
    category = risk_categorization(prob)
    return f"Prediction Probability: {prob:.3f}, Risk Category: {category}"


def save_calibrated_model(model, filename="calibrated_rf.joblib"):
    path = os.path.join(MODELS_DIR, filename)
    dump(model, path)


def load_calibrated_model(filename="calibrated_rf.joblib"):
    path = os.path.join(MODELS_DIR, filename)
    return load(path)
