import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor ensemble with optimized kernels, 
    diverse base learners including Kernel Ridge and Bayesian Ridge, 
    and target transformation for improved tabular regression.
    """
    
    # Base Model 1: Ridge Regression with PowerTransform and Interactions
    ridge_pipe = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', RidgeCV(alphas=np.logspace(-3, 3, 30)))
    ])
    
    # Base Model 2: Extra Trees
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # Base Model 3: Hist Gradient Boosting
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=5,
        learning_rate=0.03,
        l2_regularization=1.5,
        random_state=42
    )
    
    # Base Model 4: Support Vector Regression with PowerTransform
    svr = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('model', SVR(C=25.0, epsilon=0.01, kernel='rbf', gamma='scale'))
    ])
    
    # Base Model 5: K-Neighbors Regressor
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsRegressor(n_neighbors=8, weights='distance'))
    ])

    # Base Model 6: Gaussian Process Regressor
    gpr_kernel = (ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + 
                  DotProduct(sigma_0=1.0) + 
                  WhiteKernel(noise_level=0.1))
    
    gpr = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('model', GaussianProcessRegressor(
            kernel=gpr_kernel, 
            n_restarts_optimizer=5, 
            normalize_y=True, 
            random_state=42
        ))
    ])

    # Base Model 7: Kernel Ridge with Laplacian Kernel
    krr = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler()),
        ('model', KernelRidge(kernel='laplacian', alpha=0.1, gamma=0.1))
    ])

    # Base Model 8: Bayesian Ridge
    br = Pipeline([
        ('scaler', StandardScaler()),
        ('model', BayesianRidge())
    ])
    
    # Define the ensemble using Stacking
    stack = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('et', et),
            ('hgb', hgb),
            ('svr', svr),
            ('knn', knn),
            ('gpr', gpr),
            ('krr', krr),
            ('br', br)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Use TransformedTargetRegressor with QuantileTransformer.
    # Reducing n_quantiles slightly to improve generalization on small data.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 300), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
