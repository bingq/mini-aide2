import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RationalQuadratic
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a Gaussian Process Regressor (GPR) using a mixture of Matern and 
    RationalQuadratic kernels with Automatic Relevance Determination (ARD).
    
    GPR is highly effective for small datasets (N < 1000). This implementation:
    1. Combines Matern (nu=2.5) and RationalQuadratic kernels to capture 
       multi-scale non-linear relationships.
    2. Uses ARD (individual length scales per feature) to identify feature importance.
    3. Employs TransformedTargetRegressor for robust target scaling.
    4. Sets wide length-scale bounds to allow the optimizer to effectively 
       ignore irrelevant features.
    """
    n_features = X_train.shape[1]
    
    # Define the composite kernel:
    # Matern (nu=2.5) for smooth, local non-linearities.
    # RationalQuadratic for capturing variations across different length scales.
    # WhiteKernel to estimate and account for observation noise.
    # ARD is enabled by passing a vector of ones for length_scale.
    
    k_matern = Matern(
        length_scale=np.ones(n_features), 
        length_scale_bounds=(1e-3, 1e6), 
        nu=2.5
    )
    
    k_rq = RationalQuadratic(
        length_scale=1.0, 
        alpha=1.0,
        length_scale_bounds=(1e-3, 1e6),
        alpha_bounds=(1e-2, 1e3)
    )
    
    kernel = ConstantKernel(1.0, (1e-3, 1e4)) * (k_matern + k_rq) + WhiteKernel(
        noise_level=1e-2, 
        noise_level_bounds=(1e-5, 1e1)
    )

    # The GPR model with 10 restarts to find a good local maximum of the LML
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=False,  # Handled by TransformedTargetRegressor
        random_state=42
    )

    # Pipeline: Scale features, then apply GPR to a scaled target.
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', TransformedTargetRegressor(
            regressor=gpr,
            transformer=StandardScaler()
        ))
    ])
    
    # Fit the model to the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
