import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer, SplineTransformer
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    # 1. Gradient Boosting: Robust non-linear patterns with early stopping
    hgb = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.02,
        max_depth=4,
        l2_regularization=5.0,
        min_samples_leaf=15,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42
    )
    
    # 2. SVR with Splines: Captures smooth non-linearities
    svr_spline = Pipeline([
        ('scaler', StandardScaler()),
        ('spline', SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ('svr', SVR(kernel='rbf', C=10.0, epsilon=0.02, gamma='scale'))
    ])
    
    # 3. Kernel Ridge: Polynomial mapping for global interactions
    krr = Pipeline([
        ('scaler', StandardScaler()),
        ('krr', KernelRidge(kernel='polynomial', degree=2, alpha=0.1))
    ])

    # 4. Gaussian Process: High-quality uncertainty-aware regression
    gpr_kernel = C(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-2)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=2, random_state=42))
    ])
    
    # 5. Extra Trees: Variance reduction via randomization
    et = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    )

    # 6. Ridge with Splines and Interactions: Flexible linear model
    ridge_spline = Pipeline([
        ('scaler', StandardScaler()),
        ('spline', SplineTransformer(n_knots=3, degree=3, include_bias=False)),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])
    
    # 7. KNN: Local structure capture
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=7, weights='distance'))
    ])

    # Combine models in a Stacking Regressor
    # ElasticNetCV as meta-learner for robust weight assignment with L1/L2 balance
    stack = StackingRegressor(
        estimators=[
            ('hgb', hgb),
            ('svr_spline', svr_spline),
            ('krr', krr),
            ('gpr', gpr),
            ('et', et),
            ('ridge_spline', ridge_spline),
            ('knn', knn)
        ],
        final_estimator=ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5),
        cv=5,
        n_jobs=1,
        passthrough=False
    )
    
    # Wrap the ensemble in a TransformedTargetRegressor
    # QuantileTransformer helps handle non-normal target distributions
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 300), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Predict on the test set
    return model.predict(X_test)
