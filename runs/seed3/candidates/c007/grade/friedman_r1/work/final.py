import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor ensemble.
    Combines Polynomial Ridge, SVR, KNN, Gaussian Process, and HistGradientBoosting.
    Uses RidgeCV as a meta-learner and QuantileTransformer for target scaling.
    """
    
    # 1. Polynomial Ridge: Captures linear and quadratic interactions
    poly_ridge = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # 2. SVR: Captures complex non-linearities using the RBF kernel
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=20.0, epsilon=0.05, kernel='rbf', gamma='scale'))
    ])
    
    # 3. KNN: Captures local patterns in the feature space
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=5, weights='distance'))
    ])

    # 4. Gaussian Process: Excellent for smooth non-linearities in small datasets
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.1),
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    # 5. HistGradientBoosting: Captures non-linear patterns via gradient-boosted trees
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=3,
        learning_rate=0.04,
        l2_regularization=2.0,
        random_state=42
    )
    
    # Define the base estimators for stacking
    estimators = [
        ('poly_ridge', poly_ridge),
        ('svr', svr),
        ('knn', knn),
        ('gpr', gpr),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final meta-learner to blend predictions
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor.
    # QuantileTransformer helps normalize the target distribution for better MSE optimization.
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=QuantileTransformer(output_distribution='normal', n_quantiles=max(100, len(y_train)//5))
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
