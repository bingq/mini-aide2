import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains an ensemble of classifiers to improve accuracy on tabular data.
    The ensemble includes Random Forest, Extra Trees, SVC, and HistGradientBoosting.
    """
    # Random Forest: Robust to outliers and captures non-linear relationships.
    rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
    
    # Extra Trees: Similar to RF but with more randomization, often better for small datasets.
    et = ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42)
    
    # SVC: Effective in high-dimensional spaces; requires scaling and benefits from normalization.
    # Using probability=True for soft voting.
    svc = make_pipeline(
        StandardScaler(), 
        PowerTransformer(method='yeo-johnson'),
        SVC(probability=True, C=1.0, kernel='rbf', random_state=42)
    )
    
    # HistGradientBoosting: Efficient gradient boosting implementation.
    hgb = HistGradientBoostingClassifier(
        max_iter=100, 
        learning_rate=0.05, 
        max_depth=5, 
        l2_regularization=1.0, 
        random_state=42
    )
    
    # Voting Classifier: Combines the four models using soft voting.
    # Weights are slightly tuned to favor models that typically generalize well on small data.
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('et', et),
            ('svc', svc),
            ('hgb', hgb)
        ],
        voting='soft',
        weights=[1, 1.2, 1.2, 1]
    )
    
    # Fit the ensemble on the training data
    ensemble.fit(X_train, y_train)
    
    # Return the predicted class labels for the test set
    return ensemble.predict(X_test)
