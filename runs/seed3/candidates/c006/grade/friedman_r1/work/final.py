import numpy as np
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    # Base learners for the stacking ensemble
    
    # 1. SVR: Robust non-linear model for small datasets
    svr = SVR(kernel='rbf', C=15.0, epsilon=0.02, gamma='scale')
    
    # 2. GradientBoostingRegressor: Captures complex interactions
    # Increased n_estimators and decreased learning_rate for finer fitting
    gbr = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        random_state=42
    )
    
    # 3. GaussianProcessRegressor: Excellent for small data
    # Matern kernel (nu=2.5) provides a smooth functional form
    gpr = GaussianProcessRegressor(
        kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1)),
        normalize_y=False,
        random_state=42,
        n_restarts_optimizer=5
    )
    
    # 4. BayesianRidge: Provides a robust linear approach with automatic regularization
    br = BayesianRidge()
    
    # 5. KernelRidge: Complements SVR and GPR with a different regularization approach
    kr = KernelRidge(kernel='rbf', alpha=0.1, gamma=None)
    
    # Stacking ensemble combining diverse base learners
    # Using RidgeCV as final_estimator for stable weighting of base models
    stacking_model = StackingRegressor(
        estimators=[
            ('svr', svr),
            ('gbr', gbr),
            ('gpr', gpr),
            ('br', br),
            ('kr', kr)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Pipeline: Spline Features -> Scaling -> Stacking
    # knots='quantile' ensures robust basis functions across feature distributions
    # n_knots=3 balances complexity and overfitting for 500 rows
    pipeline = Pipeline([
        ('spline', SplineTransformer(n_knots=3, degree=3, knots='quantile', include_bias=False)),
        ('scaler', StandardScaler()),
        ('regressor', stacking_model)
    ])
    
    # Use TransformedTargetRegressor with PowerTransformer (Yeo-Johnson)
    # This helps normalize the target distribution and stabilize variance
    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Train the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
