import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust StackingRegressor using GPR, BayesianRidge, and ExtraTrees.
    Optimized for small datasets (500 rows) and 10 features.
    """
    n_features = X_train.shape[1]
    
    # 1. Gaussian Process Regressor: Excellent for small datasets.
    # Using nu=2.5 for a smoother function which often generalizes better.
    gpr_kernel = (ConstantKernel(1.0, (1e-2, 1e3)) * 
                  Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e3), nu=2.5) + 
                  WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1)))
    
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=3, random_state=42)
    )
    
    # 2. Bayesian Ridge: Highly robust linear model that handles noise well.
    br = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )
    
    # 3. Extra Trees Regressor: Highly randomized ensemble of trees.
    # Effective at capturing non-linearities without overfitting on small data.
    et = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=7,
        min_samples_leaf=2,
        random_state=42
    )
    
    # Define the stacking ensemble.
    # RidgeCV is used as a meta-learner to find the optimal linear combination.
    stack = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('br', br),
            ('et', et)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        passthrough=False
    )
    
    # Wrap the stack in a TransformedTargetRegressor to standardize the target y.
    # This is vital for GPR and regularization-based models.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data.
    model.fit(X_train, y_train)
    
    # Return predictions for the test set.
    return model.predict(X_test)
