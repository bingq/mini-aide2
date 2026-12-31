import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RationalQuadratic
from sklearn.preprocessing import RobustScaler, PolynomialFeatures, QuantileTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor wrapped in a TransformedTargetRegressor.
    Combines diverse learners: GPR, SVR, Tree-based models, KNN, and Bayesian Ridge.
    """
    
    # Define a complex kernel for Gaussian Process Regression
    # Combining Matern and RationalQuadratic to capture both smooth and non-smooth variations
    gpr_kernel = (ConstantKernel(1.0) * 
                  (Matern(length_scale=1.0, nu=1.5) + RationalQuadratic(length_scale=1.0, alpha=0.1)) + 
                  WhiteKernel(noise_level=1e-2))

    # Define a diverse set of base learners
    estimators = [
        # 1. RidgeCV with Polynomial Features and Quantile Transformation
        ('poly_ridge', make_pipeline(
            QuantileTransformer(n_quantiles=min(len(X_train), 300), output_distribution='normal', random_state=42),
            PolynomialFeatures(degree=2, interaction_only=False), 
            RidgeCV(alphas=np.logspace(-3, 3, 10))
        )),
        # 2. SVR: Robustly scaled and tuned for non-linear patterns
        ('svr', make_pipeline(
            RobustScaler(), 
            SVR(C=30.0, epsilon=0.01, kernel='rbf', gamma='scale')
        )),
        # 3. Gaussian Process Regressor: Excellent for small N datasets
        ('gpr', make_pipeline(
            RobustScaler(),
            GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, random_state=42)
        )),
        # 4. HistGradientBoostingRegressor: Robust to various scales, slightly more conservative
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=300, 
            learning_rate=0.03, 
            max_depth=4, 
            l2_regularization=5.0,
            min_samples_leaf=20,
            random_state=42
        )),
        # 5. ExtraTreesRegressor: High variance reduction
        ('et', ExtraTreesRegressor(
            n_estimators=500, 
            max_depth=8, 
            min_samples_split=5, 
            min_samples_leaf=2,
            bootstrap=True,
            random_state=42, 
            n_jobs=1
        )),
        # 6. KNeighborsRegressor: Captures local structure
        ('knn', make_pipeline(
            RobustScaler(),
            KNeighborsRegressor(n_neighbors=9, weights='distance', p=2)
        )),
        # 7. BayesianRidge: Robust linear model for small datasets
        ('bayesian_ridge', make_pipeline(
            StandardScaler(),
            BayesianRidge()
        ))
    ]
    
    # Use StackingRegressor with RidgeCV as the meta-learner.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        passthrough=False, 
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution.
    # Using StandardScaler for target transformation is robust for R^2 optimization.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=StandardScaler()
    )
    
    # Fit the ensemble model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
