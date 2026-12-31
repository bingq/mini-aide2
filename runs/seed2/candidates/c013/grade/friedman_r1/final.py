import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor with a Power-transformed target,
    diverse base learners, and a scaled meta-learner pipeline.
    """
    
    # Define a diverse set of base learners optimized for small tabular datasets.
    base_learners = [
        # 1. Gradient Boosting: Captures complex non-linearities with conservative depth
        ('hgb', HistGradientBoostingRegressor(
            max_iter=200, 
            max_depth=3, 
            learning_rate=0.03, 
            l2_regularization=10.0,
            min_samples_leaf=20,
            random_state=42
        )),
        
        # 2. Polynomial Ridge: Captures linear effects and second-order interactions
        ('poly_ridge', make_pipeline(
            StandardScaler(), 
            PolynomialFeatures(degree=2, include_bias=False), 
            RidgeCV(alphas=np.logspace(-2, 4, 20))
        )),
        
        # 3. Spline Ridge: Captures smooth non-linear relationships
        ('spline_ridge', make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=5, degree=3),
            RidgeCV(alphas=np.logspace(-2, 4, 20))
        )),
        
        # 4. SVR: Robust non-linear regression using RBF kernel
        ('svr', make_pipeline(
            StandardScaler(),
            SVR(kernel='rbf', C=10.0, epsilon=0.05)
        )),
        
        # 5. Kernel Ridge: Alternative non-linear kernel method
        ('krr', make_pipeline(
            StandardScaler(),
            KernelRidge(kernel='rbf', alpha=0.5, gamma=0.02)
        )),
        
        # 6. Extra Trees: Randomized ensemble to reduce variance
        ('et', ExtraTreesRegressor(
            n_estimators=500, 
            max_depth=5, 
            min_samples_leaf=5, 
            random_state=42
        )),
        
        # 7. Gaussian Process: Uses RationalQuadratic kernel for multi-scale patterns
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=RationalQuadratic(length_scale=1.0, alpha=0.1) + WhiteKernel(noise_level=0.1),
                normalize_y=True,
                random_state=42
            )
        )),
        
        # 8. KNN: Local pattern recognition with distance weighting
        ('knn', make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=9, weights='distance')
        ))
    ]
    
    # Meta-learner: A pipeline that scales inputs (predictions + raw features) 
    # before applying RidgeCV. This is vital when using passthrough=True.
    meta_learner = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-2, 3, 20))
    )
    
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5,
        passthrough=True,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor using Yeo-Johnson transformation.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the ensemble model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
