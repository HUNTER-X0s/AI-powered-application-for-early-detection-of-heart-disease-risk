import os
import joblib
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import RFE
import numpy as np
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")
os.makedirs(MODELS_DIR, exist_ok=True)


def optimize_random_forest(X, y):
    param_grid = {
        'rf__n_estimators': [200, 300, 400, 500],
        'rf__max_depth': [None, 20, 30, 40],
        'rf__min_samples_split': [2, 5, 10],
        'rf__min_samples_leaf': [1, 2, 4],
        'rf__max_features': ['sqrt', 'log2', 0.7],
        'rf__bootstrap': [True, False]
    }
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid.fit(X, y)
    joblib.dump(grid.best_estimator_, os.path.join(MODELS_DIR, "optimized_random_forest.joblib"))
    return grid.best_params_


def optimize_svm(X, y):
    param_dist = {
        'C': [0.1, 1, 10],
        'gamma': ['scale'],
        'kernel': ['rbf']
    }
    svc = SVC(class_weight='balanced', probability=True, random_state=42)
    rand = RandomizedSearchCV(svc, param_distributions=param_dist, n_iter=5, cv=3, scoring='f1', n_jobs=-1)
    rand.fit(X, y)
    joblib.dump(rand.best_estimator_, os.path.join(MODELS_DIR, "optimized_svm.joblib"))
    return rand.best_params_


def build_nn_model(input_dim, learning_rate=0.001, dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, activation='relu', input_shape=(input_dim,)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model


def optimize_neural_network(X, y, cv_folds=3, early_stopping=None):
    param_grid = {
        'model__input_dim': [X.shape[1]],
        'model__learning_rate': [0.001],
        'model__dropout_rate': [0.2],
        'batch_size': [32],
        'epochs': [50]
    }

    keras_clf = KerasClassifier(
        model=build_nn_model,
        verbose=0,
        callbacks=[early_stopping] if early_stopping else None
    )

    grid = GridSearchCV(
        keras_clf,
        param_grid,
        cv=cv_folds,
        scoring='f1',
        n_jobs=1
    )
    grid.fit(X, y)
    joblib.dump(grid.best_estimator_, os.path.join(MODELS_DIR, "optimized_nn.joblib"))
    return grid.best_params_


def select_features_rfe(X, y):
    model = LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=300, random_state=42)
    selector = RFE(model, n_features_to_select=10, step=1)
    selector = selector.fit(X, y)
    selected_features = selector.support_
    joblib.dump(selector, os.path.join(MODELS_DIR, "rfe_selector.joblib"))
    return selected_features


def lasso_feature_selection(X, y):
    lasso = Lasso(alpha=0.01)
    lasso.fit(X, y)
    selected_features = np.where(lasso.coef_ != 0)[0]
    return selected_features
