import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RBF
from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a stacking ensemble regressor with target transformation.
    
    The ensemble includes:
    1. Gaussian Process Regressor with a composite Matern and RBF kernel.
    2. Kernel Ridge Regression for efficient non-linear mapping.
    3. HistGradientBoostingRegressor for capturing tree-based interactions.
    4. RidgeCV as a linear baseline.
    """
    
    # 1. Gaussian Process Regressor: Excellent for small N, high-dimensional spaces.
    # Using a sum of Matern and RBF kernels to capture different scales of smoothness.
    gpr_kernel = (ConstantKernel(1.0) * 
                  (Matern(length_scale=1.0, nu=1.5) + RBF(length_scale=1.0)) + 
                  WhiteKernel(noise_level=0.1))
    
    gpr = GaussianProcessRegressor(
        kernel=gpr_kernel,
        alpha=1e-2,
        n_restarts_optimizer=10,
        random_state=42
    )
    
    # 2. Kernel Ridge: Similar to GPR but uses squared error loss with l2 regularization.
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(kernel='poly', degree=2, alpha=0.1)
    )
    
    # 3. HistGradientBoostingRegressor: Robust to outliers and captures non-linearities.
    hgbr = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=3,
        learning_rate=0.03,
        l2_regularization=1.0,
        random_state=42
    )
    
    # 4. RidgeCV: Strong linear baseline with built-in leave-one-out cross-validation.
    ridge = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )
    
    estimators = [
        ('gpr', gpr),
        ('krr', krr),
        ('hgbr', hgbr),
        ('ridge', ridge)
    ]
    
    # Stacking ensemble with RidgeCV as the meta-learner to prevent overfitting.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Feature preprocessing: PowerTransformer (Yeo-Johnson) to stabilize variance and minimize skewness.
    feature_pipeline = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        stacking_model
    )
    
    # Target transformation: Apply PowerTransformer to the target variable as well.
    model = TransformedTargetRegressor(
        regressor=feature_pipeline,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
