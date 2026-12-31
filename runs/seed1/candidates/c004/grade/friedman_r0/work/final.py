import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PowerTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Define diverse base models
    base_models = [
        ('gbr', GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)),
        ('hgbr', HistGradientBoostingRegressor(max_iter=250, max_depth=5, learning_rate=0.05, l2_regularization=1.0, random_state=42)),
        ('rf', RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=42)),
        ('et', ExtraTreesRegressor(n_estimators=250, max_depth=10, min_samples_leaf=1, random_state=42)),
        ('mlp', make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, alpha=0.5, random_state=42))),
        ('knn', make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights='distance'))),
        ('svr', make_pipeline(StandardScaler(), SVR(C=15, epsilon=0.05, gamma='scale'))),
        ('gpr', make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=Matern(nu=1.5) + WhiteKernel(noise_level=1e-5), random_state=42))),
        ('poly_ridge', make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), RidgeCV(alphas=np.logspace(-3, 3, 10))))
    ]

    # Use RidgeCV as the meta-learner for robust combination of predictions
    meta_learner = RidgeCV(alphas=np.logspace(-3, 3, 15))

    # Create the stacking regressor
    stacking_regressor = StackingRegressor(
        estimators=base_models,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution
    # Yeo-Johnson power transform is robust and handles various distributions well
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)
    
    return predictions
