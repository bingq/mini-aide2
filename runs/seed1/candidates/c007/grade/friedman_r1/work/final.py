import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor with target transformation on the training data 
    and returns predictions for the test data.
    """
    
    # Define base learners with appropriate scaling for distance-based/gradient-based models
    base_learners = [
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=5, l2_regularization=1.0, random_state=42
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=1
        )),
        ('gbr', GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(C=10.0, epsilon=0.05, kernel='rbf')
        )),
        ('mlp', make_pipeline(
            StandardScaler(), 
            MLPRegressor(
                hidden_layer_sizes=(64, 32), activation='relu', solver='adam', 
                alpha=0.01, max_iter=1000, random_state=42
            )
        )),
        ('knn', make_pipeline(
            StandardScaler(), 
            KNeighborsRegressor(n_neighbors=7, weights='distance')
        ))
    ]
    
    # Use RidgeCV as the meta-learner for robust combination of base model outputs
    stack = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Generate predictions
    predictions = model.predict(X_test)
    
    return predictions
