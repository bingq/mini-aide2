import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Define kernels for Gaussian Process
    # Matern kernel is a generalization of RBF that is less smooth, often better for real data
    gp_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)

    # Base estimators for the stack
    estimators = [
        ('gbr', GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.04, max_depth=4, 
            subsample=0.8, random_state=42
        )),
        ('etr', ExtraTreesRegressor(
            n_estimators=400, max_depth=12, min_samples_split=5, 
            random_state=42, n_jobs=1
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(kernel='rbf', C=15.0, epsilon=0.05, gamma='scale')
        )),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(kernel=gp_kernel, alpha=1e-9, n_restarts_optimizer=5, random_state=42)
        )),
        ('krr', make_pipeline(
            RobustScaler(),
            KernelRidge(kernel='polynomial', degree=2, alpha=0.5)
        ))
    ]

    # Stacking Regressor with RidgeCV as the final aggregator
    # Using TransformedTargetRegressor to normalize the target distribution during training
    model = TransformedTargetRegressor(
        regressor=StackingRegressor(
            estimators=estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
            cv=5,
            n_jobs=1
        ),
        transformer=StandardScaler()
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Predict on the test set
    predictions = model.predict(X_test)
    
    return predictions
