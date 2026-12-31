import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, QuantileTransformer, PowerTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a highly diversified StackingRegressor combining Spline Ridge, Robust SVR, 
    Gaussian Process, Polynomial Bayesian Ridge, Kernel Ridge, KNN, and tree ensembles.
    Uses RidgeCV as a meta-learner and PowerTransformer for the target.
    """
    
    # 1. Spline Ridge: Captures smooth non-linear effects locally
    spline_ridge = make_pipeline(
        SplineTransformer(n_knots=5, degree=3, include_bias=False),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # 2. Robust SVR: Uses QuantileTransformer to normalize feature distributions
    svr = make_pipeline(
        QuantileTransformer(n_quantiles=min(len(X_train), 500), output_distribution='normal', random_state=42),
        SVR(kernel='rbf', C=25.0, epsilon=0.02, gamma='scale')
    )

    # 3. Gaussian Process: Highly effective for small datasets (N=500)
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=42
        )
    )

    # 4. Polynomial Bayesian Ridge: Robust linear model with interaction terms
    poly_bayesian = make_pipeline(
        PolynomialFeatures(degree=2, interaction_only=False, include_bias=False),
        StandardScaler(),
        BayesianRidge()
    )

    # 5. Kernel Ridge: Provides alternative non-linear mapping
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05)
    )

    # 6. KNN Regressor: Captures local manifold structures
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # 7. HistGradientBoosting: Captures complex non-linear interactions
    hgb = HistGradientBoostingRegressor(
        max_iter=300, 
        max_depth=4, 
        learning_rate=0.03, 
        l2_regularization=1.0,
        random_state=42
    )

    # 8. ExtraTreesRegressor: Reduces variance through extreme randomization
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=9,
        min_samples_split=2,
        random_state=42,
        n_jobs=1
    )

    # Define the Stacking Regressor
    # RidgeCV is used as the meta-learner to balance the diverse base models
    stack = StackingRegressor(
        estimators=[
            ('spline_ridge', spline_ridge),
            ('svr', svr),
            ('gp', gp),
            ('poly_bayesian', poly_bayesian),
            ('krr', krr),
            ('knn', knn),
            ('hgb', hgb),
            ('et', et)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )

    # Wrap the ensemble in a TransformedTargetRegressor
    # PowerTransformer (Yeo-Johnson) helps normalize the target distribution
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
