import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor with a diverse set of base learners, including an 
    anisotropic Gaussian Process Regressor for better feature relevance determination.
    """
    
    # 1. Gaussian Process Regressor: Uses anisotropic Matern kernel (ARD).
    # length_scale as an array of ones allows the model to learn a scale for each feature.
    n_features = X_train.shape[1]
    gpr_model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=[1.0] * n_features, nu=2.5) + WhiteKernel(noise_level=1e-2),
            n_restarts_optimizer=10,
            random_state=42
        )
    )

    # 2. Polynomial Ridge: Captures quadratic interactions.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 25))
    )
    
    # 3. HistGradientBoosting: Conservative boosting for small data.
    hgb_model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        l2_regularization=2.0,
        random_state=42
    )
    
    # 4. Support Vector Regressor (SVR): Effective in high-dimensional spaces.
    svr_model = make_pipeline(
        StandardScaler(),
        SVR(C=20.0, epsilon=0.05, gamma='scale')
    )

    # 5. Extra Trees Regressor: Robust ensemble method.
    et_model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=12,
        max_features=1.0,
        min_samples_leaf=2,
        random_state=42
    )

    # 6. K-Neighbors Regressor: Captures local patterns.
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # Define base learners
    estimators = [
        ('gpr', gpr_model),
        ('poly_ridge', poly_ridge),
        ('hgb', hgb_model),
        ('svr', svr_model),
        ('et', et_model),
        ('knn', knn_model)
    ]
    
    # Stacking with RidgeCV as the meta-learner.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to scale the target y.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit and predict
    model.fit(X_train, y_train)
    return model.predict(X_test)
