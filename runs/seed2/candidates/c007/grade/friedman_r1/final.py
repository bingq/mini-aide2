import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor with TransformedTargetRegressor, combining 
    Polynomial Ridge, Gradient Boosting, SVR, and Gaussian Process Regression.
    """
    
    # Base Model 1: Polynomial Ridge Regression
    # Captures global smooth trends and feature interactions.
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])
    
    # Base Model 2: Gradient Boosting Regressor
    # Uses Huber loss for robustness against outliers in small datasets.
    gbr = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        loss='huber',
        random_state=42
    )
    
    # Base Model 3: Support Vector Regressor (SVR)
    # Uses PowerTransformer (Yeo-Johnson) to normalize feature distributions.
    svr = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('svr', SVR(C=25.0, epsilon=0.02, kernel='rbf'))
    ])

    # Base Model 4: Gaussian Process Regressor (GPR)
    # Uses a Matern kernel with ARD to model complex dependencies.
    n_features = X_train.shape[1]
    gpr_kernel = (
        C(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=[1.0] * n_features, length_scale_bounds=(1e-2, 1e2), nu=1.5) + 
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )
    
    gpr = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=3, random_state=42))
    ])
    
    # Stacking Regressor
    # Combines the diverse strengths of the four base models.
    stacking_model = StackingRegressor(
        estimators=[
            ('poly_ridge', poly_ridge),
            ('gbr', gbr),
            ('svr', svr),
            ('gpr', gpr)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 15)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire ensemble in a TransformedTargetRegressor
    # This applies a Yeo-Johnson transformation to the target y during fit and inverse during predict.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Return the predictions for the test set
    return model.predict(X_test)
