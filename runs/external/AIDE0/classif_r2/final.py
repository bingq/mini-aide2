import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegressionCV, RidgeClassifierCV
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingClassifier with a diverse set of base learners (ExtraTrees, SVC, 
    HistGradientBoosting, LogisticRegressionCV, and GaussianNB) and a RidgeClassifierCV meta-learner.
    Includes PowerTransformer and StandardScaler for robust feature normalization.
    """
    # Define base learners optimized for a small dataset (500 rows).
    # Added GaussianNB to increase ensemble diversity with a probabilistic baseline.
    base_learners = [
        ('et', ExtraTreesClassifier(
            n_estimators=300, 
            max_depth=10, 
            min_samples_leaf=3, 
            random_state=42
        )),
        ('svc', SVC(
            C=1.0, 
            kernel='rbf', 
            probability=True, 
            random_state=42
        )),
        ('hgb', HistGradientBoostingClassifier(
            max_iter=100, 
            max_depth=5, 
            l2_regularization=3.0, 
            random_state=42
        )),
        ('lr', LogisticRegressionCV(
            cv=5, 
            max_iter=2000, 
            scoring='neg_log_loss',
            random_state=42
        )),
        ('gnb', GaussianNB())
    ]

    # Use RidgeClassifierCV as the final aggregator (meta-learner).
    # It is robust to multicollinearity among the base learners' probability outputs.
    stacking_model = StackingClassifier(
        estimators=base_learners,
        final_estimator=RidgeClassifierCV(),
        cv=5,
        stack_method='predict_proba',
        passthrough=False
    )

    # Preprocessing pipeline:
    # 1. PowerTransformer (Yeo-Johnson) stabilizes variance and makes data more Gaussian.
    # 2. StandardScaler ensures features are centered and scaled for SVC, LR, and GNB.
    model = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('classifier', stacking_model)
    ])

    # Train the ensemble model
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
