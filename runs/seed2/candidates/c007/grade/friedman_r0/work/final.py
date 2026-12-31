import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust StackingRegressor with target transformation on the training data.
    
    Improvements:
    1. TransformedTargetRegressor: Normalizes the target distribution using Yeo-Johnson.
    2. KNeighborsRegressor: Captures local manifold structure.
    3. RationalQuadratic Kernel: Provides a more flexible GPR prior than Matern alone.
    4. Enhanced Regularization: Adjusted HGBR and ExtraTrees for small-sample stability.
    """
    
    # Base model 1: Extra Trees (Robust to noise)
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=9,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    )
    
    # Base model 2: SVR with PowerTransformer
    svr = make_pipeline(
        PowerTransformer(),
        StandardScaler(),
        SVR(kernel='rbf', C=30.0, epsilon=0.01, gamma='scale')
    )
    
    # Base model 3: Polynomial Ridge (Interactions)
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True),
        RidgeCV(alphas=np.logspace(-2, 4, 25))
    )

    # Base model 4: HistGradientBoosting (Regularized)
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=4,
        learning_rate=0.03,
        l2_regularization=5.0,
        min_samples_leaf=10,
        random_state=42
    )

    # Base model 5: Gaussian Process (RationalQuadratic kernel)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=1.0 * RationalQuadratic(length_scale=1.0, alpha=0.1) + WhiteKernel(noise_level=0.1),
            random_state=42,
            n_restarts_optimizer=3
        )
    )
    
    # Base model 6: KNN (Local patterns)
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # Define the stacking ensemble
    stack = StackingRegressor(
        estimators=[
            ('et', et),
            ('svr', svr),
            ('poly_ridge', poly_ridge),
            ('hgb', hgb),
            ('gpr', gpr),
            ('knn', knn)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 15)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a target transformer to handle non-normal target distributions
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Return predictions
    return model.predict(X_test)
