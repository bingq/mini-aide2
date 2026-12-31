import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, LassoCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor on the training data and returns predictions for the test data.
    
    Base learners:
    - RidgeCV: Linear model with built-in cross-validation for alpha.
    - LassoCV: Linear model with L1 regularization and built-in cross-validation.
    - SVR: Support Vector Regression with RBF kernel, effective for non-linear relationships.
    - ExtraTreesRegressor: Highly randomized ensemble of trees to reduce variance.
    - HistGradientBoostingRegressor: Efficient gradient boosting for tabular data.
    - MLPRegressor: Small neural network to capture complex interactions.
    
    Meta-learner:
    - RidgeCV: Robust linear combination of base learner predictions.
    """
    
    # Define base learners with scaling where necessary
    base_learners = [
        ('ridge', make_pipeline(StandardScaler(), RidgeCV())),
        ('lasso', make_pipeline(StandardScaler(), LassoCV())),
        ('svr', make_pipeline(StandardScaler(), SVR(kernel='rbf', C=10.0, epsilon=0.05))),
        ('extratrees', ExtraTreesRegressor(n_estimators=200, min_samples_split=5, random_state=42)),
        ('hgb', HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=42)),
        ('mlp', make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), 
                                                            activation='relu', 
                                                            solver='adam', 
                                                            max_iter=1000, 
                                                            alpha=0.01,
                                                            random_state=42)))
    ]
    
    # Meta-learner to combine base learner predictions
    meta_learner = RidgeCV()
    
    # Stacking Regressor
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1  # Ensure single-core usage as per requirements
    )
    
    # Use TransformedTargetRegressor to scale the target y
    # This helps models like SVR and MLP which are sensitive to target scale
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=StandardScaler()
    )
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Predict on test data
    predictions = model.predict(X_test)
    
    return predictions
