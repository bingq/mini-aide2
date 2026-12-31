import numpy as np
from sklearn.linear_model import RidgeCV, ElasticNetCV, BayesianRidge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer, SplineTransformer, QuantileTransformer
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust ensemble using StackingRegressor with KFold for 
    stable meta-feature generation and a diverse set of base learners.
    """
    
    # Base learner 1: Spline + Polynomial Ridge Regression
    poly_spline_ridge = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('spline', SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # Base learner 2: Support Vector Regression
    svr = Pipeline([
        ('quantile', QuantileTransformer(n_quantiles=100, output_distribution='normal', random_state=42)),
        ('scaler', StandardScaler()),
        ('regressor', SVR(kernel='rbf', C=20.0, epsilon=0.05, gamma='scale'))
    ])
    
    # Base learner 3: Gaussian Process Regressor
    gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', GaussianProcessRegressor(
            kernel=gpr_kernel, 
            n_restarts_optimizer=2, 
            normalize_y=True, 
            random_state=42
        ))
    ])

    # Base learner 4: Multi-layer Perceptron
    mlp = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation='relu',
            solver='lbfgs',
            alpha=1.0,
            max_iter=2000,
            random_state=42
        ))
    ])

    # Base learner 5: HistGradientBoostingRegressor
    hgbr = HistGradientBoostingRegressor(
        max_iter=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
    
    # Base learner 6: ExtraTreesRegressor
    etr = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # Base learner 7: Bayesian Ridge
    bayesian_ridge = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True)),
        ('scaler', StandardScaler()),
        ('regressor', BayesianRidge())
    ])

    # Define the ensemble using Stacking
    estimators = [
        ('poly_spline_ridge', poly_spline_ridge),
        ('svr', svr),
        ('gpr', gpr),
        ('mlp', mlp),
        ('hgbr', hgbr),
        ('etr', etr),
        ('bayesian_ridge', bayesian_ridge)
    ]
    
    # Use KFold (not RepeatedKFold) to satisfy StackingRegressor requirements
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=kf,
        n_jobs=1
    )
    
    # Wrap the entire stack in a TransformedTargetRegressor.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
