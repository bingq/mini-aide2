import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor with five diverse base learners:
    1. Polynomial Ridge with PowerTransformer (Yeo-Johnson)
    2. Support Vector Regression (SVR) with RBF kernel
    3. ExtraTreesRegressor for randomized ensemble learning
    4. HistGradientBoostingRegressor for gradient-boosted decision trees
    5. Gaussian Process Regressor (GPR) with Matern kernel
    Uses TransformedTargetRegressor with QuantileTransformer for target normalization.
    """
    
    # Base learner 1: Polynomial Ridge with PowerTransformer
    poly_ridge = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 15)))
    ])
    
    # Base learner 2: SVR
    # Parameters tuned for a balance between bias and variance on small datasets.
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=35.0, epsilon=0.04, kernel='rbf', gamma='scale'))
    ])
    
    # Base learner 3: ExtraTrees
    # High randomization helps prevent overfitting on small sample sizes.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # Base learner 4: HistGradientBoostingRegressor
    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=1.5,
        random_state=42
    )

    # Base learner 5: Gaussian Process Regressor
    # Matern kernel is excellent for modeling smooth but complex functions in low dimensions.
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.1),
            n_restarts_optimizer=3,
            random_state=42
        ))
    ])
    
    # Define the stacking ensemble
    estimators = [
        ('poly_ridge', poly_ridge),
        ('svr', svr),
        ('et', et),
        ('hgb', hgb),
        ('gpr', gpr)
    ]
    
    # Meta-learner: RidgeCV to combine predictions linearly and prevent overfitting.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 15)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor.
    # QuantileTransformer maps the target to a normal distribution to stabilize learning.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=QuantileTransformer(
            n_quantiles=min(len(X_train), 400), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
