import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor on the provided training data and returns
    predictions for the test set.
    """
    # Define base learners with diverse inductive biases
    # 1. Gradient Boosting with Huber loss for robustness to outliers
    gbr = GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.04,
        max_depth=4,
        loss='huber',
        random_state=42
    )
    
    # 2. Histogram-based Gradient Boosting
    hgbr = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.04,
        max_depth=5,
        l2_regularization=0.1,
        random_state=42
    )
    
    # 3. Random Forest for bagging-based variance reduction
    rf = RandomForestRegressor(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # 4. Support Vector Regression with RBF kernel
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15, epsilon=0.05, gamma='scale')
    )
    
    # 5. K-Nearest Neighbors for local geometric structure
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # Define the stacking ensemble
    estimators = [
        ('gbr', gbr),
        ('hgbr', hgbr),
        ('rf', rf),
        ('svr', svr),
        ('knn', knn)
    ]
    
    # Use RidgeCV as the meta-learner to combine predictions
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )

    # Preprocessing: Add interaction terms and scale
    # Interaction terms help capture feature dependencies without the full complexity of degree-2 polynomials
    model = make_pipeline(
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        StandardScaler(),
        stacking_regressor
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)
    
    return predictions
