from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_voting_classifier():
    estimators = [
        ('lr', LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
        ('svc', Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(kernel='linear', probability=True, class_weight='balanced', random_state=42))
        ]))
    ]
    return VotingClassifier(estimators=estimators, voting='soft')

def build_bagging_classifier():
    base_model = LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42)
    return BaggingClassifier(estimator=base_model, n_estimators=10, random_state=42)

def build_stacking_classifier():
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
        ('svc', Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(kernel='linear', probability=True, class_weight='balanced', random_state=42))
        ]))
    ]
    final_estimator = LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42)
    return StackingClassifier(estimators=estimators, final_estimator=final_estimator, passthrough=True)
