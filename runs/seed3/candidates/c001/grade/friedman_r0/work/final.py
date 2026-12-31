import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, DotProduct, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor ensemble using GPR, SVR, HGBR, and ExtraTrees
    optimized for a small dataset (500 rows, 10 features).
    """
    
    # Kernel for GPR: Matern nu=2.5 for smoother functions than nu=1.5, 
    # plus DotProduct for linear trends and WhiteKernel for noise.
    gpr_kernel = (ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                  DotProduct(sigma_0=1.0) + 
                  WhiteKernel(noise_level=0.1))
    
    base_estimators = [
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=500, 
            learning_rate=0.03, 
            max_depth=5, 
            l2_regularization=2.0,
            min_samples_leaf=10,
            random_state=42
        )),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=gpr_kernel, 
                alpha=0.05, 
                normalize_y=True, 
                random_state=42
            )
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(C=20.0, epsilon=0.01, kernel='rbf', gamma='scale')
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=500, 
            max_depth=12, 
            min_samples_leaf=1, 
            bootstrap=True,
            random_state=42,
            n_jobs=1
        )),
        ('ridge', make_pipeline(
            StandardScaler(), 
            RidgeCV(alphas=np.logspace(-3, 5, 30))
        ))
    ]
    
    # Use RidgeCV as the final aggregator. 
    # Stacking with 5-fold cross-validation to generate meta-features.
    stack = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble on the training data
    stack.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return stack.predict(X_test)
