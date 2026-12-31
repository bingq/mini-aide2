import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, DotProduct, RationalQuadratic
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler, PowerTransformer, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a refined StackingRegressor with a diverse ensemble of models:
    GPR (Matern + RationalQuadratic), Extra Trees, SVR, Kernel Ridge, 
    Spline-augmented Ridge, Polynomial Bayesian Ridge, KNN, and HistGradientBoosting.
    Uses RidgeCV as a meta-learner for stable weight assignment.
    """
    
    # 1. Gaussian Process: Hybrid kernel for local non-linearities and global trends.
    gpr_kernel = (1.0 * Matern(length_scale=1.0, nu=1.5) * 
                  RationalQuadratic(length_scale=1.0, alpha=0.1) + 
                  1.0 * DotProduct(sigma_0=1.0) + 
                  WhiteKernel(noise_level=1e-2))
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, normalize_y=True, random_state=42)
    )
    
    # 2. Extra Trees: High variance reduction, tuned for small datasets.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=1
    )
    
    # 3. SVR: Robust to outliers in feature space.
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=15.0, epsilon=0.01, gamma='scale')
    )
    
    # 4. Kernel Ridge: Captures polynomial interactions.
    krr = make_pipeline(
        PowerTransformer(),
        KernelRidge(kernel='polynomial', degree=2, alpha=0.1)
    )
    
    # 5. Spline Ridge: Captures additive non-linear effects.
    spline_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )
    
    # 6. Polynomial Bayesian Ridge: Captures interactions with probabilistic regularization.
    poly_br = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True),
        BayesianRidge()
    )

    # 7. KNN: Captures local patterns.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # 8. HistGradientBoosting: Captures complex interactions.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=2.0,
        random_state=42
    )
    
    # Define the ensemble
    estimators = [
        ('gpr', gpr),
        ('et', et),
        ('svr', svr),
        ('krr', krr),
        ('spline_ridge', spline_ridge),
        ('poly_br', poly_br),
        ('knn', knn),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final aggregator for better stability than Lasso on correlated inputs.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 4, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a target transformer to normalize y distribution.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
