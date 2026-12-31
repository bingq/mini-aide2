import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a Gaussian Process Regressor using a composite kernel (Matern + DotProduct)
    with Automatic Relevance Determination (ARD). Both features and target are 
    transformed using the Yeo-Johnson PowerTransformer to stabilize variance 
    and minimize skewness, making the data more suitable for GPR.
    """
    # Number of features for ARD (Automatic Relevance Determination)
    n_features = X_train.shape[1]

    # Define a composite kernel:
    # (Constant * Matern) captures local non-linearities with ARD.
    # (Constant * DotProduct) captures global linear trends.
    # WhiteKernel accounts for observation noise.
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(
            length_scale=np.ones(n_features), 
            length_scale_bounds=(1e-2, 1e2), 
            nu=2.5
        ) + 
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e2)) +
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    )

    # Initialize GPR with a moderate number of restarts to balance 
    # optimization quality and the 60-second time limit.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        random_state=42
    )

    # Use TransformedTargetRegressor with PowerTransformer for the target variable.
    # This maps the target to a more Gaussian distribution.
    model = TransformedTargetRegressor(
        regressor=gpr,
        transformer=PowerTransformer(method='yeo-johnson', standardize=True)
    )

    # Create a pipeline that applies PowerTransformer to the input features.
    # Yeo-Johnson is robust to various distributions and handles zero/negative values.
    pipeline = Pipeline([
        ('scaler', PowerTransformer(method='yeo-johnson', standardize=True)),
        ('regressor', model)
    ])

    # Fit the pipeline on the training data.
    pipeline.fit(X_train, y_train)

    # Generate and return predictions for the test set.
    return pipeline.predict(X_test)
