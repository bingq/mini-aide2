import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RBF
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures, QuantileTransformer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble of ExtraTrees, SVR, Gaussian Process, and a 
    Hybrid (Spline + Poly) Ridge model using a VotingRegressor.
    Refined with an anisotropic GP kernel and ExtraTrees for better small-sample generalization.
    """
    
    # 1. ExtraTreesRegressor: Highly randomized ensemble, often better than HGB for small N
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_split=5,
        bootstrap=True,
        n_jobs=1,
        random_state=42
    )
    
    # 2. SVR: Effective for small datasets with non-linear relationships
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=22.0, epsilon=0.04, kernel='rbf', gamma='scale')
    )
    
    # 3. Gaussian Process Regressor: Using an anisotropic composite kernel
    # length_scale is an array of ones to enable Automatic Relevance Determination (ARD)
    n_features = X_train.shape[1]
    gpr_kernel = (ConstantKernel(1.0) * 
                  (Matern(length_scale=np.ones(n_features), nu=1.5) + 
                   RBF(length_scale=np.ones(n_features))) + 
                  WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1)))
    
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=10, random_state=42)
    )
    
    # 4. Hybrid Ridge: Combines Polynomial and Spline features
    hybrid_features = make_union(
        PolynomialFeatures(degree=2, include_bias=False),
        SplineTransformer(n_knots=4, degree=3, include_bias=False, knots='quantile')
    )
    hybrid_ridge = make_pipeline(
        StandardScaler(),
        hybrid_features,
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # Combine the models using a VotingRegressor
    # Weights prioritize SVR and GPR which are strong on this scale of data
    ensemble = VotingRegressor(
        estimators=[
            ('et', et),
            ('svr', svr),
            ('gpr', gpr),
            ('hybrid_ridge', hybrid_ridge)
        ],
        weights=[0.8, 1.2, 1.2, 0.8]
    )
    
    # Use TransformedTargetRegressor with QuantileTransformer to normalize target distribution
    model = TransformedTargetRegressor(
        regressor=ensemble,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 500), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate and return predictions
    return model.predict(X_test)
