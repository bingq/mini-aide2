import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge, ElasticNetCV
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, QuantileTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor ensemble incorporating Splines, Polynomial Interactions,
    GPR, SVR, KRR, KNN, and Tree-based models, with a Quantile target transformation.
    """
    
    # 1. Spline + Interaction Model: Captures smooth non-linearities and pairwise interactions.
    spline_poly_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, include_bias=False),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 15))
    )
    
    # 2. SVR: Robust to outliers and effective for non-linear mappings.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=25.0, epsilon=0.02, kernel='rbf', gamma='scale')
    )
    
    # 3. Kernel Ridge: Captures smooth transitions with squared error loss.
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=0.2, kernel='rbf', gamma=0.05)
    )
    
    # 4. Gaussian Process Regressor: Uses Matern kernel for robust non-parametric regression.
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2),
            n_restarts_optimizer=5,
            random_state=42
        )
    )
    
    # 5. KNeighborsRegressor: Captures local patterns in the feature space.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # 6. HistGradientBoostingRegressor: Captures complex non-linear interactions.
    hgbr = HistGradientBoostingRegressor(
        max_iter=400, 
        learning_rate=0.02, 
        max_depth=4, 
        l2_regularization=5.0,
        random_state=42
    )
    
    # 7. RandomForestRegressor: Reduces variance through bagging.
    rf = RandomForestRegressor(
        n_estimators=400, 
        max_depth=7, 
        min_samples_leaf=4,
        random_state=42, 
        n_jobs=1
    )

    # 8. BayesianRidge: Stable linear model.
    bayesian_ridge = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )
    
    # Define the heterogeneous base learners.
    base_learners = [
        ('spline_poly', spline_poly_ridge),
        ('svr', svr),
        ('krr', krr),
        ('gpr', gpr),
        ('knn', knn),
        ('hgbr', hgbr),
        ('rf', rf),
        ('br', bayesian_ridge)
    ]
    
    # Use ElasticNetCV as the meta-learner to blend predictions with L1/L2 regularization.
    stacker = StackingRegressor(
        estimators=base_learners,
        final_estimator=ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stacker in a TransformedTargetRegressor.
    # QuantileTransformer maps the target to a normal distribution.
    model = TransformedTargetRegressor(
        regressor=stacker,
        transformer=QuantileTransformer(n_quantiles=min(len(y_train), 500), 
                                        output_distribution='normal', 
                                        random_state=42)
    )
    
    # Fit the ensemble on the training data.
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return model.predict(X_test)
