import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a stacking ensemble of regressors with a transformed target and returns predictions.
    """
    # Define base learners with slightly tuned hyperparameters for a small dataset
    base_learners = [
        ('rf', RandomForestRegressor(n_estimators=200, max_depth=7, random_state=42)),
        ('et', ExtraTreesRegressor(n_estimators=200, max_depth=9, random_state=42)),
        ('gbr', GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42)),
        ('hgb', HistGradientBoostingRegressor(max_iter=150, max_depth=5, random_state=42)),
        ('knn', KNeighborsRegressor(n_neighbors=7, weights='distance')),
        ('svr', SVR(kernel='rbf', C=10.0, epsilon=0.05, gamma='scale')),
        ('mlp', MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', 
                             max_iter=1000, early_stopping=True, random_state=42))
    ]

    # Use RidgeCV as the final estimator for robust meta-learning
    stacking_regressor = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )

    # Create a pipeline with scaling and the stacking regressor
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('stacker', stacking_regressor)
    ])

    # Wrap the pipeline in a TransformedTargetRegressor to normalize the target distribution
    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)
    
    return predictions
