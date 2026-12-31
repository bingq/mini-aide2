import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.preprocessing import PowerTransformer, PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust StackingRegressor using PowerTransformer, PolynomialFeatures, 
    StandardScaler, and an ensemble of RidgeCV, SVR, ExtraTrees, RandomForest, 
    BayesianRidge, and HistGradientBoosting.
    """
    # Define base estimators
    # RidgeCV: Linear model with interactions via PolynomialFeatures
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 30))
    
    # SVR: Non-linear kernel-based model. C and epsilon tuned for precise fitting.
    svr = SVR(kernel='rbf', C=20.0, epsilon=0.01, gamma='scale')
    
    # ExtraTrees: High variance reduction, excellent for small datasets.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=9,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # RandomForest: Captures complex non-linear interactions.
    rf = RandomForestRegressor(
        n_estimators=500, 
        max_depth=8, 
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # BayesianRidge: Provides a stable linear baseline with adaptive regularization.
    br = BayesianRidge()
    
    # HistGradientBoosting: Efficient boosting for capturing non-linearities.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=3.0,
        random_state=42
    )
    
    # Define the stacking ensemble
    # The final_estimator (meta-learner) is RidgeCV for stable blending of diverse predictions.
    estimators = [
        ('ridge', ridge),
        ('svr', svr),
        ('et', et),
        ('rf', rf),
        ('br', br),
        ('hgb', hgb)
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Create a pipeline with Polynomial Interactions, PowerTransformer, and Scaling
    # 1. PolynomialFeatures(interaction_only=True) helps linear models see feature pairings.
    # 2. PowerTransformer (Yeo-Johnson) maps data toward a Gaussian distribution.
    # 3. StandardScaler ensures unit variance for SVR, RidgeCV, and BayesianRidge.
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('regressor', stacking_regressor)
    ])
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
