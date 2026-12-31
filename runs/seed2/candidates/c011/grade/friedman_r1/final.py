import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C, RationalQuadratic
from sklearn.preprocessing import PowerTransformer, StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor wrapped in a TransformedTargetRegressor.
    Uses diverse base learners (Ridge, ExtraTrees, HistGradientBoosting, SVR, GPR)
    and an ElasticNetCV meta-learner.
    """
    
    # Define kernels for Gaussian Process Regression.
    # Combining Matern and RationalQuadratic allows capturing both smooth and multi-scale variations.
    gpr_kernel = (C(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                  C(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + 
                  WhiteKernel(noise_level=1e-2))

    # Define base learners with specific preprocessing pipelines.
    base_learners = [
        ('ridge_poly', make_pipeline(
            PowerTransformer(method='yeo-johnson'),
            PolynomialFeatures(degree=2, interaction_only=True),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 3, 10))
        )),
        
        ('et', ExtraTreesRegressor(
            n_estimators=500, 
            min_samples_leaf=2, 
            max_features=0.8, 
            bootstrap=True,
            random_state=42,
            n_jobs=1
        )),
        
        ('hgb', HistGradientBoostingRegressor(
            max_iter=300, 
            learning_rate=0.05, 
            max_depth=4, 
            l2_regularization=1.5,
            random_state=42
        )),
        
        ('svr', make_pipeline(
            PowerTransformer(), 
            StandardScaler(),
            SVR(C=20.0, epsilon=0.05, kernel='rbf', gamma='scale')
        )),
        
        ('gpr', make_pipeline(
            PowerTransformer(), 
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=gpr_kernel, 
                n_restarts_optimizer=5, 
                random_state=42
            )
        ))
    ]
    
    # Use ElasticNetCV as the meta-learner.
    meta_learner = ElasticNetCV(
        l1_ratio=[.1, .5, .7, .9, .95, .99, 1],
        alphas=np.logspace(-4, 1, 20),
        cv=5,
        random_state=42
    )
    
    # StackingRegressor with 5-fold cross-validation.
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire stack in a TransformedTargetRegressor to normalize the target distribution.
    # This helps the meta-learner and linear base learners handle potential skewness.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data.
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return model.predict(X_test)
