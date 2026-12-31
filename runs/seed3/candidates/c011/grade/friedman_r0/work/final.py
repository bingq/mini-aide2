import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, PowerTransformer, PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline, FeatureUnion

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor using a diverse set of base learners:
    Spline-Poly-Ridge, SVR, GPR, ExtraTrees, HGB, and KNN.
    Optimized for small tabular datasets with target transformation.
    """
    
    # 1. Spline-Poly Ridge: Captures both smooth local non-linearities and global interactions
    spline_poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('features', FeatureUnion([
            ('spline', SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
        ])),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])
    
    # 2. SVR: Robust non-linear regression using the RBF kernel
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=20.0, epsilon=0.02, kernel='rbf', gamma='scale'))
    ])
    
    # 3. Gaussian Process: Matern kernel with optimized variance and noise
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1),
            alpha=1e-6,
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    # 4. ExtraTrees: Highly randomized trees to reduce variance on small data
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=7,
        min_samples_leaf=3,
        max_features=0.7,
        random_state=42,
        n_jobs=1
    )

    # 5. HistGradientBoosting: Captures complex non-linear interactions
    hgb = HistGradientBoostingRegressor(
        max_iter=100,
        max_depth=3,
        learning_rate=0.07,
        random_state=42
    )

    # 6. KNN: Captures local neighborhood patterns
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=6, weights='distance'))
    ])
    
    # Define the stacking ensemble
    estimators = [
        ('spline_poly_ridge', spline_poly_ridge),
        ('svr', svr),
        ('gpr', gpr),
        ('et', et),
        ('hgb', hgb),
        ('knn', knn)
    ]
    
    # Use RidgeCV as the meta-learner to blend predictions robustly
    # Ridge is often more stable than Lasso when base model predictions are correlated
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap in TransformedTargetRegressor using PowerTransformer for target normalization
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
