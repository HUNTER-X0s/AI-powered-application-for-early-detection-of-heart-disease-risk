import sys
import os
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.append("../scripts")
from data_cleaning import clean_dataset
from feature_engineering import create_derived_features, encode_all_categoricals, normalize_features, standardize_features
from scripts.risk_system import (
    risk_categorization,
    calculate_risk_score,
    confidence_interval,
    explanation,
    calibrate_model,
    save_calibrated_model,
    load_calibrated_model
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")

# --- Integrate full pipeline ---
def integrate_pipeline(df):
    # Step 1: Clean dataset
    df_cleaned = clean_dataset(df)
    
    # Step 2: Derived features
    df_features = create_derived_features(df_cleaned)
    
    # Step 3: Encode categorical columns automatically
    df_encoded = encode_all_categoricals(df_features)
    
    # Step 4: Normalize & standardize selected columns
    norm_cols = ['chol', 'trestbps'] if all(x in df_encoded.columns for x in ['chol', 'trestbps']) else []
    std_cols = ['thalch', 'oldpeak'] if all(x in df_encoded.columns for x in ['thalch', 'oldpeak']) else []
    
    if norm_cols:
        df_encoded = normalize_features(df_encoded, norm_cols)
    if std_cols:
        df_encoded = standardize_features(df_encoded, std_cols)
    
    return df_encoded

class HeartDiseasePredictor:
    def __init__(self, model_type="Random Forest"):
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = self.load_model()
    
    def load_model(self):
        filename = {
            "Random Forest": "optimized_random_forest.joblib",
            "SVM": "optimized_svm.joblib", 
            "Neural Network": "optimized_nn.joblib"
        }.get(self.model_type)
        return joblib.load(os.path.join(MODELS_DIR, filename))
    
    def preprocess(self, X):
        return self.scaler.fit_transform(X)
    
    def predict_probability(self, X):
        X_scaled = self.preprocess(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_scaled)[:, 1]
        else:
            # Fallback (e.g., neural network may not support predict_proba directly)
            return self.model.predict(X_scaled)
    
    def predict(self, X):
        # X should already be preprocessed data, so directly get probabilities
        probs = self.predict_probability(X)
        categories = [risk_categorization(p) for p in probs]
        scores = [calculate_risk_score(p) for p in probs]
        intervals = [confidence_interval(p) for p in probs]
        explanations = [explanation(p) for p in probs]
        
        return {
            "probabilities": probs.tolist(),
            "categories": categories,
            "scores": scores,
            "confidence_intervals": intervals,
            "explanations": explanations
        }