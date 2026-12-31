import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, ConstantKernel
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor combining Gaussian Process (RationalQuadratic), 
    Polynomial Ridge, K-Neighbors, SVR, and ExtraTrees to predict continuous targets.
    """
    # 1. Gaussian Process: Excellent for small N. 
    # RationalQuadratic kernel can be seen as a scale mixture of RBF kernels.
    gp_kernel = ConstantKernel(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + \
                WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42))
    ])

    # 2. Polynomial Ridge: Captures linear and quadratic interactions.
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('model', RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])

    # 3. K-Neighbors: Captures local similarity patterns.
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsRegressor(n_neighbors=5, weights='distance'))
    ])

    # 4. SVR: Effective for non-linear relationships in small datasets.
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(C=10.0, epsilon=0.05, kernel='rbf'))
    ])

    # 5. Extra Trees: Robust non-linear ensemble that resists overfitting.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=1
    )

    # Define the stacking ensemble with diverse base learners
    base_learners = [
        ('gpr', gpr),
        ('poly_ridge', poly_ridge),
        ('knn', knn),
        ('svr', svr),
        ('et', et)
    ]

    # Use RidgeCV as the final estimator for stable blending of predictions
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )

    # Wrap in TransformedTargetRegressor to standardize the target variable
    # This helps stabilize the training of distance-based and kernel-based models.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return predictions for the test set
    return model.predict(X_test)
