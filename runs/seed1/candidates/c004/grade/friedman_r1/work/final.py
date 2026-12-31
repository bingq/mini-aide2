import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor ensemble with target transformation 
    to predict real-valued targets for the given test features.
    """
    
    # Define base learners with specific hyperparameters suited for small datasets
    base_estimators = [
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=200, 
            learning_rate=0.05, 
            max_depth=5, 
            l2_regularization=0.1,
            random_state=42
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(C=10.0, epsilon=0.05, kernel='rbf')
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=300, 
            max_depth=10, 
            min_samples_split=5, 
            random_state=42,
            n_jobs=1
        )),
        ('mlp', make_pipeline(
            StandardScaler(), 
            MLPRegressor(
                hidden_layer_sizes=(64, 32), 
                activation='relu', 
                solver='adam', 
                max_iter=1000, 
                early_stopping=True,
                random_state=42
            )
        ))
    ]
    
    # Use RidgeCV as the final aggregator to prevent overfitting at the meta-level
    stacking_regressor = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the ensemble in a TransformedTargetRegressor to scale the target y
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
