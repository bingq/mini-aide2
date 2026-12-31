import numpy as np
from sklearn.ensemble import StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C, DotProduct
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor combining GPR, SVR, and Ridge.
    
    Improvements:
    1. Model Swap: Replaced HistGradientBoosting with SVR (RBF), which is generally 
       more robust and performs better on small tabular datasets (N < 1000).
    2. Enhanced GPR Kernel: Combined Matern(nu=1.5) with a DotProduct kernel to 
       capture both complex local variations and global linear trends.
    3. Stacking with Passthrough: Enabled 'passthrough=True' in StackingRegressor, 
       allowing the RidgeCV meta-learner to access original features, which helps 
       regularize the ensemble predictions.
    4. Consistent Preprocessing: Used PowerTransformer (Yeo-Johnson) for both 
       features and target to handle non-normality and heteroscedasticity.
    """
    
    # Define the GPR base model with a hybrid kernel
    n_features = X_train.shape[1]
    gpr_kernel = (
        C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(n_features), nu=1.5) +
        DotProduct(sigma_0=1.0) +
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )
    
    gpr = GaussianProcessRegressor(
        kernel=gpr_kernel,
        n_restarts_optimizer=5,
        random_state=42
    )

    # Define base estimators for the stack
    # SVR and GPR are excellent for small N, Ridge provides a linear baseline
    estimators = [
        ('gpr', Pipeline([
            ('scaler', StandardScaler()),
            ('reg', gpr)
        ])),
        ('svr', Pipeline([
            ('scaler', StandardScaler()),
            ('reg', SVR(C=10.0, epsilon=0.1, kernel='rbf'))
        ])),
        ('ridge', Pipeline([
            ('scaler', StandardScaler()),
            ('reg', RidgeCV(alphas=np.logspace(-3, 3, 10)))
        ]))
    ]

    # Stacking Regressor with RidgeCV as the final aggregator.
    # passthrough=True allows the meta-learner to see the original features.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        passthrough=True,
        n_jobs=1
    )

    # Wrap the entire stack in a TransformedTargetRegressor to handle target normalization
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Feature preprocessing pipeline
    # PowerTransformer helps stabilize variance and makes the data more Gaussian-like
    feature_transformer = PowerTransformer(method='yeo-johnson')
    
    try:
        X_train_transformed = feature_transformer.fit_transform(X_train)
        X_test_transformed = feature_transformer.transform(X_test)
    except Exception:
        # Fallback if PowerTransformer fails (e.g., zero variance features)
        X_train_transformed = X_train
        X_test_transformed = X_test

    # Fit and predict
    model.fit(X_train_transformed, y_train)
    y_pred = model.predict(X_test_transformed)

    return y_pred
