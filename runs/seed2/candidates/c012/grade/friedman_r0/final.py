import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import PowerTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized Gaussian Process Regressor with a hybrid kernel.
    
    Improvements:
    1. Hybrid Kernel: Combines Matern (local non-linearity) and DotProduct (global linear trends).
    2. PowerTransformer: Uses Yeo-Johnson transformation to normalize feature distributions.
    3. ARD: Automatic Relevance Determination is applied to the Matern component.
    """
    n_features = X_train.shape[1]
    
    # Define a hybrid kernel:
    # - Matern component for local, non-linear variations (nu=2.5 for smoothness).
    # - DotProduct component for global linear trends.
    # - WhiteKernel to estimate and account for observation noise.
    matern_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(n_features), 
        length_scale_bounds=(1e-2, 1e2), 
        nu=2.5
    )
    
    linear_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * DotProduct(
        sigma_0=1.0, 
        sigma_0_bounds=(1e-3, 1e2)
    )
    
    noise_kernel = WhiteKernel(
        noise_level=1e-2, 
        noise_level_bounds=(1e-5, 1e1)
    )
    
    composite_kernel = matern_kernel + linear_kernel + noise_kernel

    # Create a pipeline with PowerTransformer and GPR.
    # PowerTransformer (Yeo-Johnson) is more robust than StandardScaler for 
    # non-Gaussian distributed features.
    # normalize_y=True centers the target, which is essential for GPR.
    model = Pipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('gpr', GaussianProcessRegressor(
            kernel=composite_kernel, 
            normalize_y=True,
            n_restarts_optimizer=10, 
            random_state=42
        ))
    ])

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    y_pred = model.predict(X_test)

    return y_pred
