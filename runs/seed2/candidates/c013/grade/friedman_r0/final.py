import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, RobustScaler
from sklearn.ensemble import StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    # 1. Gaussian Process with ARD (Automatic Relevance Determination)
    # Matern kernel with nu=1.5 is often a good balance between smoothness and flexibility.
    ard_kernel = ConstantKernel(1.0) * Matern(
        length_scale=np.ones(X_train.shape[1]), 
        length_scale_bounds=(1e-2, 1e3), 
        nu=1.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', GaussianProcessRegressor(kernel=ard_kernel, n_restarts_optimizer=5, random_state=42))
    ])

    # 2. Kernel Ridge Regression (KRR)
    # KRR with an RBF kernel is excellent for small datasets and captures non-linearities differently than GPR.
    krr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05))
    ])

    # 3. Polynomial Ridge Regression
    # Captures global polynomial interactions between features.
    poly_ridge = Pipeline([
        ('scaler', RobustScaler()),
        ('poly', PolynomialFeatures(degree=2, interaction_only=False)),
        ('model', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])

    # Combine models using a StackingRegressor
    # We use RidgeCV as the final estimator to learn how to weight the base learners.
    # cv=5 is used for the internal cross-validation to generate meta-features.
    stacking_ensemble = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('krr', krr),
            ('poly_ridge', poly_ridge)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )

    # Wrap the ensemble in a TransformedTargetRegressor to normalize the target distribution.
    # This helps models like Ridge and GPR which assume normally distributed errors.
    model = TransformedTargetRegressor(
        regressor=stacking_ensemble,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Predict on the test data
    return model.predict(X_test)
