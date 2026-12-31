import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge, LassoCV
from sklearn.preprocessing import StandardScaler, QuantileTransformer, PolynomialFeatures
from sklearn.kernel_approximation import Nystroem
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a refined stacked ensemble of regressors optimized for small datasets.
    Combines Gaussian Process, Extra Trees, HistGradientBoosting, SVR, 
    Nystroem Ridge, Polynomial Bayesian Ridge, and KNN with target transformation.
    """
    
    # 1. Gaussian Process: Matern kernel with WhiteKernel for noise handling.
    gp_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1))
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=10, random_state=42)
    )

    # 2. HistGradientBoosting: Captures non-linear interactions with regularization.
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=5,
        l2_regularization=10.0,
        random_state=42
    )

    # 3. Extra Trees: Highly randomized to reduce variance on small samples.
    et = ExtraTreesRegressor(
        n_estimators=400,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=1
    )

    # 4. SVR: Effective for capturing global non-linear structures.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=20.0, epsilon=0.01, kernel='rbf', gamma='scale')
    )

    # 5. Nystroem Ridge: Approximates RBF kernel mapping for linear regression.
    nystroem_ridge = make_pipeline(
        StandardScaler(),
        Nystroem(kernel='rbf', n_components=120, random_state=42),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # 6. KNN: Captures local manifold structure.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # 7. Polynomial Bayesian Ridge: Captures explicit 2nd-order interactions.
    poly_br = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=False),
        BayesianRidge()
    )

    # Define the stack
    estimators = [
        ('gpr', gpr),
        ('hgb', hgb),
        ('et', et),
        ('svr', svr),
        ('nystroem', nystroem_ridge),
        ('knn', knn),
        ('poly_br', poly_br)
    ]

    # Use StackingRegressor with LassoCV as the final aggregator.
    # LassoCV helps select the most relevant base models by enforcing sparsity.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=LassoCV(cv=5, random_state=42, max_iter=2000),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution.
    # QuantileTransformer maps the target to a normal distribution.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=QuantileTransformer(
            n_quantiles=min(len(X_train), 500),
            output_distribution='normal',
            random_state=42
        )
    )

    # Fit the ensemble on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
