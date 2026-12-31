import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust ensemble using SVR, Spline-based Ridge, and Gradient Boosting.
    Optimized for small datasets (N=500) and 10 numeric features.
    """
    
    # Base model 1: Spline-based Ridge Regression with Interactions
    # Splines capture local non-linearities, PolynomialFeatures capture interactions.
    model1 = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, include_bias=False),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )
    
    # Base model 2: Support Vector Regression (SVR)
    # RBF kernel is highly effective for small datasets with low dimensionality.
    model2 = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale')
    )
    
    # Base model 3: HistGradientBoostingRegressor
    # Uses a smaller number of iterations and shallow trees to prevent overfitting on 500 rows.
    model3 = HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.05,
        max_depth=3,
        l2_regularization=5.0,
        random_state=42
    )
    
    # Meta-estimator: RidgeCV
    # Learns the optimal combination of base model predictions.
    stack = StackingRegressor(
        estimators=[
            ('spline_ridge', model1),
            ('svr', model2),
            ('hgb', model3)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # TransformedTargetRegressor scales the target variable to mean 0 and variance 1.
    # This is crucial for SVR and Ridge performance.
    regressor = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the ensemble on the training data
    regressor.fit(X_train, y_train)
    
    # Return the predicted values for the test set
    return regressor.predict(X_test)
