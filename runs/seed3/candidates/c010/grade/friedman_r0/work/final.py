import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a high-performance StackingRegressor combining Polynomial Ridge, SVR, 
    HistGradientBoosting, KNN, and Gaussian Process Regression with a LassoCV meta-learner.
    """
    
    # 1. Linear/Quadratic Path: Polynomial features + RidgeCV
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )
    
    # 2. Non-linear Path: SVR with RBF kernel
    svr_model = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.02, gamma='scale')
    )
    
    # 3. Gradient Boosting Path: HistGradientBoostingRegressor
    hgb_model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=1.2,
        random_state=42
    )
    
    # 4. Local Structure Path: KNeighborsRegressor
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # 5. Kernel Path: Gaussian Process with RationalQuadratic kernel
    # RationalQuadratic can be seen as a scale mixture of Matern/RBF kernels.
    gp_kernel = ConstantKernel(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + WhiteKernel(noise_level=1e-2)
    gp_model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gp_kernel, 
            alpha=1e-3, 
            normalize_y=True, 
            random_state=42
        )
    )
    
    # Define the Stacking Regressor
    # Reverting to LassoCV as meta-learner based on Attempt n005's success.
    stacking_model = StackingRegressor(
        estimators=[
            ('poly_ridge', poly_ridge),
            ('svr', svr_model),
            ('hgb', hgb_model),
            ('knn', knn_model),
            ('gp', gp_model)
        ],
        final_estimator=LassoCV(cv=5, random_state=42),
        cv=5,
        n_jobs=1
    )
    
    # Use TransformedTargetRegressor with QuantileTransformer
    # Normalizing the target distribution helps the SVR and Lasso meta-learner.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 450), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
