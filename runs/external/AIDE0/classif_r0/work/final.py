import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains an ensemble of ExtraTrees, SVC, HistGradientBoosting, and KNN.
    Uses QuantileTransformer to improve the performance of distance-based models.
    Optimized for a small dataset (500 rows) with 20 numeric features.
    """
    # ExtraTrees: Robust to noise and variance on small datasets
    et = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=2,
        bootstrap=True,
        random_state=42
    )

    # SVC: Kernel-based model with QuantileTransformer for robust feature mapping
    # Using probability=True for soft voting
    svc_pipe = Pipeline([
        ('scaler', QuantileTransformer(output_distribution='normal', random_state=42)),
        ('svc', SVC(kernel='rbf', C=1.5, gamma='scale', probability=True, random_state=42))
    ])

    # HistGradientBoosting: Gradient boosting with L2 regularization
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.03,
        max_depth=6,
        l2_regularization=1.5,
        min_samples_leaf=15,
        random_state=42
    )

    # KNN: Captures local structure in the feature space
    # QuantileTransformer ensures distance metrics are not dominated by feature scales or outliers
    knn_pipe = Pipeline([
        ('scaler', QuantileTransformer(output_distribution='normal', random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=11, weights='distance'))
    ])

    # Combine models using soft voting
    # Weights are tuned to prioritize the most robust models (ET and SVC)
    ensemble = VotingClassifier(
        estimators=[
            ('et', et),
            ('svc', svc_pipe),
            ('hgb', hgb),
            ('knn', knn_pipe)
        ],
        voting='soft',
        weights=[1.2, 1.2, 0.8, 0.8]
    )

    # Fit the ensemble on the training data
    ensemble.fit(X_train, y_train)

    # Return the predicted class labels for the test set
    return ensemble.predict(X_test)
