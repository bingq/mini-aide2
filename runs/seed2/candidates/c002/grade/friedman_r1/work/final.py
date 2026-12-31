import numpy as np
from sklearn.ensemble import (
    StackingRegressor, 
    HistGradientBoostingRegressor, 
    ExtraTreesRegressor
)
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a refined StackingRegressor wrapped in a TransformedTargetRegressor.
    Optimized for small datasets (N=500-800) with 10 features.
    """
    # 1. Gradient Boosting: Robust non-linear patterns
    hgb = HistGradientBoostingRegressor(
        max_iter=250, 
        max_depth=4, 
        learning_rate=0.05, 
        l2_regularization=5.0,
        random_state=42,
        min_samples_leaf=15
    )
    
    # 2. SVR: Effective for small datasets
    svr = make_pipeline(
        StandardScaler(), 
        SVR(kernel='rbf', C=15.0, epsilon=0.02)
    )
    
    # 3. Polynomial Ridge: Captures quadratic interactions
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 20))
    )

    # 4. Extra Trees: Reduces variance through randomization
    et = ExtraTreesRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    )

    # 5. Gaussian Process: High-performing for small N, low D
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2),
            random_state=42,
            n_restarts_optimizer=3
        )
    )

    # 6. KNN: Local structure capture
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=9, weights='distance')
    )
    
    # Define the stacking ensemble
    estimators = [
        ('hgb', hgb),
        ('svr', svr),
        ('poly_ridge', poly_ridge),
        ('et', et),
        ('gpr', gpr),
        ('knn', knn)
    ]
    
    # Use RidgeCV with a narrower alpha range and passthrough=False to prevent 
    # overfitting the original features in the meta-stage on small data.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(0, 3, 20)),
        cv=5,
        passthrough=False,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution
    # Yeo-Johnson handles both positive and negative values if present.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the ensemble on the provided training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
