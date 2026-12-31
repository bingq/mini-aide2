import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV, BayesianRidge, LassoCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler, RobustScaler, SplineTransformer, PolynomialFeatures, QuantileTransformer, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

def fit_predict(X_train, y_train, X_test):
    """
    Trains a refined StackingRegressor wrapped in a TransformedTargetRegressor.
    Uses a diverse set of base learners and a LassoCV meta-learner for sparse weighting.
    """
    
    # Define base learners with diverse modeling strategies.
    base_learners = [
        ('spline_ridge', make_pipeline(
            RobustScaler(), 
            SplineTransformer(n_knots=5, degree=3, include_bias=False), 
            RidgeCV(alphas=np.logspace(-3, 3, 20))
        )),
        ('poly_ridge', make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
            RidgeCV(alphas=np.logspace(-3, 3, 20))
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(C=25.0, epsilon=0.02, kernel='rbf', gamma='scale')
        )),
        ('krr', make_pipeline(
            StandardScaler(),
            KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05)
        )),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(noise_level=1e-2),
                n_restarts_optimizer=3,
                random_state=42
            )
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=600, 
            max_depth=10, 
            min_samples_split=2, 
            min_samples_leaf=2,
            max_features=0.9,
            random_state=42,
            n_jobs=1
        )),
        ('rf', RandomForestRegressor(
            n_estimators=600,
            max_depth=10,
            min_samples_leaf=3,
            max_features='sqrt',
            random_state=42,
            n_jobs=1
        )),
        ('hgb', HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.04,
            max_depth=5,
            l2_regularization=10.0,
            min_samples_leaf=15,
            random_state=42
        )),
        ('knn', make_pipeline(
            RobustScaler(),
            KNeighborsRegressor(n_neighbors=9, weights='distance')
        )),
        ('pls', make_pipeline(
            StandardScaler(),
            PLSRegression(n_components=4)
        ))
    ]
    
    # Use LassoCV as the meta-learner to select the most relevant base learners.
    # This helps in reducing the variance of the ensemble on small datasets.
    stack = StackingRegressor(
        estimators=base_learners,
        final_estimator=LassoCV(cv=5, random_state=42),
        cv=5,
        n_jobs=1,
        passthrough=False
    )
    
    # Wrap the stack in a TransformedTargetRegressor using PowerTransformer (Yeo-Johnson).
    # This stabilizes variance and makes the target distribution more Gaussian.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the ensemble on the training data.
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return model.predict(X_test)
