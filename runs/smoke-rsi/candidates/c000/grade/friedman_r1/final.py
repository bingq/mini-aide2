import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Implements an optimized StackingRegressor using Gaussian Process, SVR, Ridge, and 
    Gradient Boosting. Incorporates PowerTransformer for feature normalization and 
    StandardScaler for target stabilization.
    """
    # Define the kernel for Gaussian Process: Matern(nu=2.5) provides a smoother
    # approximation than nu=1.5, which often helps generalization on small data.
    gp_kernel = 1.0 * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-1)
    
    # Preprocessing pipeline: Standardize then apply Yeo-Johnson transformation.
    # This helps models like Ridge, SVR, and GPR that assume more Gaussian features.
    def make_prepped_pipeline(model):
        return make_pipeline(
            StandardScaler(),
            PowerTransformer(method='yeo-johnson'),
            model
        )

    # Base learners:
    # 1. RidgeCV: Linear baseline with automatic alpha tuning.
    # 2. SVR: Kernel-based non-linear regression, robust to outliers.
    # 3. GPR: Bayesian non-linear regression, excellent for small N, D.
    # 4. HGBR: Tree-based model for capturing non-linear feature interactions.
    base_estimators = [
        ('ridge', make_prepped_pipeline(RidgeCV(alphas=np.logspace(-3, 3, 20)))),
        ('svr', make_prepped_pipeline(SVR(C=15.0, epsilon=0.05, gamma='scale'))),
        ('gpr', make_prepped_pipeline(GaussianProcessRegressor(
            kernel=gp_kernel, n_restarts_optimizer=5, random_state=42))),
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.05, 
            l2_regularization=1.0, random_state=42))
    ]
    
    # Meta-learner: RidgeCV to learn the optimal combination of base learner outputs.
    # Stacking uses 5-fold cross-validation to generate out-of-fold predictions.
    stacking_model = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the ensemble in a TransformedTargetRegressor to standardize the target.
    # This helps the meta-learner (RidgeCV) converge more effectively.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=StandardScaler()
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Return the predictions for the test set
    return model.predict(X_test)
