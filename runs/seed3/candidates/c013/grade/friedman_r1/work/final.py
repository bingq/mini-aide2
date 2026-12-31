import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import StandardScaler, SplineTransformer, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an optimized StackingRegressor using Gaussian Process with a RationalQuadratic kernel, 
    Extra Trees, Spline-based Ridge, and SVR, utilizing Yeo-Johnson normalization.
    """
    
    # 1. Gaussian Process Regressor: Using RationalQuadratic kernel for multi-scale non-linearity.
    gpr_model = Pipeline([
        ('scaler', StandardScaler()),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('gpr', GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + 
                   DotProduct(sigma_0=1.0) + WhiteKernel(noise_level=0.1),
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])

    # 2. Extra Trees Regressor: High variance reduction for small samples.
    et_model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=9,
        min_samples_leaf=2,
        bootstrap=True,
        random_state=42,
        n_jobs=1
    )

    # 3. Spline Ridge: Captures local non-linearities.
    spline_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('spline', SplineTransformer(n_knots=6, degree=3)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])

    # 4. SVR: Effective for small datasets with non-linear relationships.
    svr_model = Pipeline([
        ('scaler', StandardScaler()),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('svr', SVR(C=10.0, epsilon=0.05, kernel='rbf'))
    ])

    # Define the stacking ensemble with diverse base models
    estimators = [
        ('gpr', gpr_model),
        ('et', et_model),
        ('spline_ridge', spline_ridge),
        ('svr', svr_model)
    ]
    
    # Use RidgeCV as the meta-model for stable blending.
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 20)),
        cv=5,
        n_jobs=1
    )

    # Wrap the ensemble with target scaling (Yeo-Johnson).
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return predictions for the test set
    return model.predict(X_test)
