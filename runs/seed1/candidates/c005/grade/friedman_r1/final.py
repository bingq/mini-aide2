import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, RBF, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PowerTransformer, QuantileTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble model using Stacking, Power Transformation for features, 
    and Quantile Transformation for the target to predict real values.
    """
    # Define a robust composite kernel for GPR
    # Matern(nu=1.5) is less smooth than RBF, good for capturing local variations.
    # RBF captures smooth global trends.
    # WhiteKernel accounts for the noise inherent in small datasets.
    gp_kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * 
                 (Matern(length_scale=1.0, nu=1.5) + RBF(length_scale=1.0)) + 
                 WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1)))
    
    # Base learners for the stack
    estimators = [
        ('gpr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=10, random_state=42))
        ])),
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.03,
            max_depth=5,
            l2_regularization=1.0,
            random_state=42
        )),
        ('etr', ExtraTreesRegressor(
            n_estimators=300, 
            max_depth=10, 
            min_samples_split=4, 
            bootstrap=True,
            random_state=42
        ))
    ]
    
    # Meta-learner: RidgeCV with a wide range of alphas for regularization
    final_estimator = RidgeCV(alphas=np.logspace(-4, 4, 20))
    
    # Stacking Regressor with cross-validation
    stacker = StackingRegressor(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=1
    )
    
    # Feature preprocessing pipeline: PowerTransformer (Yeo-Johnson) makes features more Gaussian-like
    full_pipeline = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('regressor', stacker)
    ])
    
    # Wrap the entire pipeline in a TransformedTargetRegressor
    # QuantileTransformer maps the target to a normal distribution
    model = TransformedTargetRegressor(
        regressor=full_pipeline,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 400), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
