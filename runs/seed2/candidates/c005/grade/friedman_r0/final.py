import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import NuSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, PowerTransformer, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust stacking ensemble optimized for small N, small D regression.
    Combines kernel methods, tree ensembles, Bayesian models, and neural networks.
    """
    
    # 1. Nystroem + Bayesian Ridge: Approximates non-linear kernels with Bayesian regularization.
    nystroem_bayesian = make_pipeline(
        StandardScaler(),
        Nystroem(kernel='rbf', gamma=0.1, n_components=100, random_state=42),
        BayesianRidge()
    )
    
    # 2. NuSVR: Robust non-linear regression using support vectors.
    nusvr_pipe = make_pipeline(
        StandardScaler(),
        NuSVR(nu=0.5, C=10.0, kernel='rbf', gamma='scale')
    )
    
    # 3. Extra Trees: Reduces variance through extreme randomization.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=1
    )
    
    # 4. Gaussian Process Regressor: Excellent for small datasets and smooth functions.
    gpr_kernel = Matern(nu=2.5) + WhiteKernel(noise_level=0.1)
    gpr_pipe = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, alpha=1e-9, random_state=42)
    )

    # 5. MLP Regressor: Captures complex non-linearities with heavy regularization.
    mlp_pipe = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.1,
            batch_size=32,
            learning_rate_init=0.01,
            max_iter=500,
            random_state=42
        )
    )

    # 6. HistGradientBoosting: Modern boosting for robust tree-based patterns.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42
    )
    
    # 7. Weighted KNN: Captures local geometric patterns.
    knn_pipe = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # Define the stacking ensemble
    estimators = [
        ('nystroem', nystroem_bayesian),
        ('nusvr', nusvr_pipe),
        ('et', et),
        ('gpr', gpr_pipe),
        ('mlp', mlp_pipe),
        ('hgb', hgb),
        ('knn', knn_pipe)
    ]
    
    # Use RidgeCV as the meta-learner for robust weight estimation.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap in TransformedTargetRegressor with PowerTransformer (Yeo-Johnson).
    # This stabilizes variance and makes the target distribution more Gaussian.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
