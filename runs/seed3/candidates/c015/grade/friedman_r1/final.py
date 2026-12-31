import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer, QuantileTransformer
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a refined stacked ensemble of GPR (RationalQuadratic), SVR, Spline-Polynomial Ridge, 
    and Extra Trees with a constrained LassoCV meta-learner to maximize R^2.
    """
    # 1. Gaussian Process: Excellent for small datasets.
    # RationalQuadratic kernel can be seen as a scale mixture (an infinite sum) of 
    # RBF kernels with different characteristic length scales.
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=1.0 * RationalQuadratic(length_scale=1.0, alpha=0.1) + WhiteKernel(noise_level=0.1),
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])

    # 2. SVR: Effective for non-linear relationships in small feature spaces.
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', C=25.0, epsilon=0.05, gamma='scale'))
    ])

    # 3. Spline + Polynomial Ridge: Captures local and global interactions.
    linear_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('feat', Pipeline([
            ('spline', SplineTransformer(n_knots=4, degree=3, include_bias=False)),
            ('poly', PolynomialFeatures(degree=2, include_bias=False))
        ])),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])

    # 4. Extra Trees: Highly randomized ensemble.
    # max_features=1.0 to ensure full feature utilization in each tree for small N.
    et = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=4,
        max_features=1.0,
        bootstrap=False,
        random_state=42,
        n_jobs=1
    )

    # Define the stacking ensemble
    estimators = [
        ('gpr', gpr),
        ('svr', svr_pipe),
        ('lin', linear_pipe),
        ('et', et)
    ]
    
    # Use LassoCV with positive=True as the final aggregator.
    # Positive weights act as a form of constrained averaging, reducing overfitting.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=LassoCV(positive=True, cv=5, random_state=42),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor.
    # QuantileTransformer maps the target to a normal distribution.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=QuantileTransformer(
            output_distribution='normal', 
            n_quantiles=min(len(y_train), 500), 
            random_state=42
        )
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate and return predictions
    return model.predict(X_test)
