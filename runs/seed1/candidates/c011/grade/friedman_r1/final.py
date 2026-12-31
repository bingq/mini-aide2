import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust ensemble (StackingRegressor) on the provided training data 
    and returns predictions for the test set.
    """
    
    # Define base learners with diverse characteristics
    # ExtraTrees is highly randomized and robust to overfitting on small datasets
    et = ExtraTreesRegressor(
        n_estimators=500, 
        max_depth=12, 
        min_samples_split=5, 
        random_state=42, 
        n_jobs=1
    )
    
    # HistGradientBoosting is efficient and handles non-linearities well
    hgb = HistGradientBoostingRegressor(
        max_iter=300, 
        max_depth=5, 
        learning_rate=0.05, 
        l2_regularization=1.0,
        random_state=42
    )
    
    # SVR is effective for high-dimensional/small datasets; requires scaling
    svr = make_pipeline(
        StandardScaler(), 
        SVR(C=20.0, epsilon=0.05, kernel='rbf')
    )
    
    # MLP captures complex interactions; requires scaling and regularization
    mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32), 
            activation='relu', 
            alpha=0.5, 
            max_iter=1000, 
            random_state=42
        )
    )

    # Combine base learners using a StackingRegressor
    # RidgeCV is used as the final estimator to prevent overfitting at the meta-level
    estimators = [
        ('et', et),
        ('hgb', hgb),
        ('svr', svr),
        ('mlp', mlp)
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )

    # Use TransformedTargetRegressor to scale the target variable (y)
    # This often helps regression models converge better and improves R^2
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )

    # Fit the model and predict
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return predictions
