import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct, RationalQuadratic
from sklearn.preprocessing import PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    GPR with TransformedTargetRegressor and a multi-scale hybrid kernel.
    
    - PowerTransformer (Yeo-Johnson) is applied to both features and the target to 
      normalize distributions and stabilize variance.
    - The hybrid kernel combines Matern (local), RationalQuadratic (multi-scale), 
      and DotProduct (linear) components.
    - TransformedTargetRegressor ensures the GPR operates on a Gaussian-like target space.
    """
    
    # Define the kernel:
    # 1. Matern (nu=2.5) for smooth local variations.
    # 2. RationalQuadratic for capturing variations at multiple length scales.
    # 3. DotProduct for global linear trends.
    # 4. WhiteKernel for explicit noise modeling.
    n_features = X_train.shape[1]
    
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e3), nu=2.5) +
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        RationalQuadratic(length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-2, 1e3)) +
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e2)) +
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )

    # Base GPR model
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=0.0,  # Noise is handled by WhiteKernel
        normalize_y=False, # Handled by TransformedTargetRegressor
        n_restarts_optimizer=5, # Balanced for speed and global optima search
        random_state=42
    )

    # Pipeline: Feature scaling followed by the regressor
    # PowerTransformer is robust to outliers and helps Gaussian assumptions.
    pipeline = Pipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('gpr', gpr)
    ])

    # Wrap the pipeline to transform the target variable y
    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=PowerTransformer(method='yeo-johnson'),
        check_inverse=False
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    return y_pred
