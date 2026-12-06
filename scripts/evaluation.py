import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
from statsmodels.stats.contingency_tables import mcnemar
from scipy.stats import ttest_rel
import shap
from sklearn.ensemble import RandomForestClassifier

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "../reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


def load_models():
    rf_model = joblib.load(os.path.join(MODELS_DIR, "optimized_random_forest.joblib"))
    svm_model = joblib.load(os.path.join(MODELS_DIR, "optimized_svm.joblib"))
    nn_model = joblib.load(os.path.join(MODELS_DIR, "optimized_nn.joblib"))
    return {"Random Forest": rf_model, "SVM": svm_model, "Neural Network": nn_model}


def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)

        results[name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm.tolist(),
            "roc_curve": (fpr.tolist(), tpr.tolist()),
            "roc_auc": roc_auc,
            "precision_recall_curve": (precision_vals.tolist(), recall_vals.tolist())
        }

        # Save plots
        plt.figure()
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {name}')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(REPORTS_DIR, f"roc_curve_{name.replace(' ', '_')}.png"))
        plt.close()

        plt.figure()
        plt.plot(recall_vals, precision_vals, label=f'{name}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {name}')
        plt.legend()
        plt.savefig(os.path.join(REPORTS_DIR, f"precision_recall_{name.replace(' ', '_')}.png"))
        plt.close()

    return results


def statistical_tests(models, X_test, y_test):
    y_pred_rf = models["Random Forest"].predict(X_test)
    y_pred_svm = models["SVM"].predict(X_test)

    contingency = np.zeros((2, 2))
    for i in range(len(y_test)):
        contingency[y_pred_rf[i] == y_test[i], y_pred_svm[i] == y_test[i]] += 1

    mcnemar_result = mcnemar(contingency, exact=True)
    ttest_result = ttest_rel(y_pred_rf, y_pred_svm)

    return {
        "mcnemar_stat": mcnemar_result.statistic,
        "mcnemar_pvalue": mcnemar_result.pvalue,
        "ttest_stat": ttest_result.statistic,
        "ttest_pvalue": ttest_result.pvalue
    }
