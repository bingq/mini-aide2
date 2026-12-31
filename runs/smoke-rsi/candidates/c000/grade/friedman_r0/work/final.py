import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.svm import SVR, NuSVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer, PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Refined ensemble using a StackingRegressor with diverse base learners (including NuSVR and GPR),
    wrapped in a weighted VotingRegressor combining two target transformations.
    """
    # 1. Define base learners for the stack
    # RidgeCV: Robust linear model
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    
    # SVR and NuSVR: Two different SVM formulations for non-linear robustness
    svr = SVR(kernel='rbf', C=20.0, epsilon=0.01, gamma='scale')
    nusvr = NuSVR(kernel='rbf', nu=0.5, C=15.0, gamma='scale')
    
    # GaussianProcessRegressor: Matern + DotProduct kernel to capture local and global patterns
    gpr_kernel = (ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                  DotProduct(sigma_0=1.0) + 
                  WhiteKernel(noise_level=1e-2))
    gpr = GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=2, random_state=42)
    
    # ExtraTrees: High variance reduction
    et = ExtraTreesRegressor(n_estimators=500, max_depth=10, min_samples_leaf=4, 
                              random_state=42, n_jobs=1)
    
    # HistGradientBoosting: Captures complex non-linearities with strong regularization
    hgb = HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=15,
                                        learning_rate=0.05, l2_regularization=10.0, random_state=42)

    # 2. Define the stacking ensemble
    stack = StackingRegressor(
        estimators=[
            ('ridge', ridge),
            ('svr', svr),
            ('nusvr', nusvr),
            ('gpr', gpr),
            ('et', et),
            ('hgb', hgb)
        ],
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )

    # 3. Create the feature engineering pipeline
    model_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('scaler', StandardScaler()),
        ('regressor', stack)
    ])

    # 4. Wrap with Target Transformations and Ensemble
    # We use a VotingRegressor to average predictions from two different target transformers.
    # QuantileTransformer is often more robust, so we give it a slight preference.
    ttr_quantile = TransformedTargetRegressor(
        regressor=model_pipeline,
        transformer=QuantileTransformer(n_quantiles=min(len(y_train), 500), 
                                         output_distribution='normal', 
                                         random_state=42)
    )
    
    ttr_power = TransformedTargetRegressor(
        regressor=model_pipeline,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    ensemble = VotingRegressor(estimators=[
        ('quantile', ttr_quantile),
        ('power', ttr_power)
    ], weights=[1.1, 0.9])

    # Fit and predict
    ensemble.fit(X_train, y_train)
    return ensemble.predict(X_test)
