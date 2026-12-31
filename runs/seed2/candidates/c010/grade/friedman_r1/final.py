import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import StandardScaler, SplineTransformer, QuantileTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, DotProduct, ConstantKernel
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    # 1. Spline + Interactions: Captures smooth non-linearities and local interactions.
    # Using interaction_only=True to keep the feature space manageable.
    spline_model = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, include_bias=False),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        RidgeCV()
    )

    # 2. Gaussian Process Regressor: Excellent for small N, D datasets.
    # Combining Matern (non-linear) and DotProduct (linear) kernels.
    gp_kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5) + 
        DotProduct(sigma_0=1.0) + 
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    )
    gp_model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=2, random_state=42)
    )

    # 3. Extra Trees Regressor: Highly randomized to prevent overfitting on small data.
    et_model = ExtraTreesRegressor(
        n_estimators=500, 
        max_depth=8, 
        min_samples_leaf=3, 
        random_state=42,
        n_jobs=1
    )

    # 4. Support Vector Regressor: Robust non-linear estimator.
    svr_model = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=15.0, epsilon=0.05, gamma='scale')
    )

    # 5. K-Nearest Neighbors: Captures local manifold structure with distance weighting.
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=6, weights='distance')
    )

    # 6. Gradient Boosting: Using Huber loss for robustness to outliers.
    gb_model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        loss='huber',
        random_state=42
    )

    # 7. Nystroem + Ridge: Efficient kernel approximation for global non-linear patterns.
    nystroem_model = make_pipeline(
        StandardScaler(),
        Nystroem(kernel='rbf', gamma=0.05, n_components=100, random_state=42),
        RidgeCV()
    )

    # Combine models using Stacking.
    # BayesianRidge as final_estimator provides a probabilistic approach to weighting base models.
    estimators = [
        ('spline_int', spline_model),
        ('gp', gp_model),
        ('et', et_model),
        ('svr', svr_model),
        ('knn', knn_model),
        ('gb', gb_model),
        ('nystroem', nystroem_model)
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=BayesianRidge(),
        cv=5,
        n_jobs=1
    )

    # Use TransformedTargetRegressor with QuantileTransformer.
    # Mapping the target to a normal distribution stabilizes the gradients and loss calculations.
    # n_quantiles is capped to ensure enough samples per quantile.
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=QuantileTransformer(
            output_distribution='normal', 
            n_quantiles=min(len(X_train), 300), 
            random_state=42
        )
    )

    # Fit the ensemble on the training data.
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return model.predict(X_test)
