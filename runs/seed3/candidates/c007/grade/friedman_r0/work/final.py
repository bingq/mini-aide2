import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.kernel_approximation import Nystroem
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    # 1. Gaussian Process: Highly effective for small datasets.
    # We use a combination of a Constant kernel, RBF, and WhiteKernel to model noise.
    gp_kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=10, random_state=42)
    )

    # 2. Nystroem + Ridge: A powerful approximation for Kernel Ridge Regression.
    # It maps features into a higher-dimensional space using RBF kernels.
    nystroem_ridge = make_pipeline(
        StandardScaler(),
        Nystroem(kernel='rbf', gamma=0.1, n_components=100, random_state=42),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # 3. HistGradientBoosting: Captures non-linearities and feature interactions.
    hgbr = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=5.0,
        random_state=42
    )

    # 4. KNeighborsRegressor: Captures local patterns in the feature space.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # Define the stacking ensemble
    estimators = [
        ('gp', gp),
        ('nystroem', nystroem_ridge),
        ('hgbr', hgbr),
        ('knn', knn)
    ]

    # Use RidgeCV as the final aggregator (meta-learner)
    # Stacking with cross-validation helps prevent the meta-learner from overfitting.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )

    # Transform the target variable to a standard normal distribution.
    # This stabilizes the gradients and improves convergence for kernel-based models.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
