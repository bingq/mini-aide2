import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an improved StackingClassifier ensemble to predict labels for X_test.
    Combines RF, Extra Trees, HistGradientBoosting, and Calibrated SVC.
    """
    # 1. Random Forest: Captures non-linear feature interactions via bagging
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # 2. Extra Trees: Provides variance reduction through extreme randomness
    et = ExtraTreesClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # 3. HistGradientBoosting: Captures patterns via additive boosting
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )
    
    # 4. SVC: Captures complex boundaries, calibrated for probability estimates
    svc = CalibratedClassifierCV(
        SVC(kernel='rbf', C=1.0, random_state=42),
        cv=5
    )
    
    # Define the meta-learner with regularization to prevent overfitting on small data
    meta_learner = LogisticRegression(max_iter=2000, C=0.1, random_state=42)

    # Create the stacking ensemble
    stacking_model = StackingClassifier(
        estimators=[
            ('rf', rf),
            ('et', et),
            ('hgb', hgb),
            ('svc', svc)
        ],
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1,
        passthrough=False
    )

    # Global preprocessing pipeline to normalize and scale features for all base learners
    model = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('classifier', stacking_model)
    ])

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return predictions for the test set
    return model.predict(X_test)
