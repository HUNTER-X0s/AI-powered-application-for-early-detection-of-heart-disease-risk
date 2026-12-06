import os
import joblib
import shap
import matplotlib.pyplot as plt

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "../reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


def feature_importance_random_forest(X_train, feature_names):
    rf_model = joblib.load(os.path.join(MODELS_DIR, "optimized_random_forest.joblib"))

    importances = rf_model.feature_importances_
    sorted_idx = importances.argsort()

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(importances)), importances[sorted_idx])
    plt.yticks(range(len(importances)), [feature_names[i] for i in sorted_idx])
    plt.xlabel('Feature Importance')
    plt.title('Random Forest Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "random_forest_feature_importance.png"))
    plt.close()


def shap_interpretability(models, X_sample):
    explainer = shap.Explainer(models["Random Forest"], X_sample)
    shap_values = explainer(X_sample)

    shap.summary_plot(
        shap_values, X_sample,
        show=False
    )
    plt.savefig(os.path.join(REPORTS_DIR, "shap_summary_plot.png"))
    plt.close()
