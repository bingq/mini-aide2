import numpy as np
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor combining SVR, Gradient Boosting, Random Forest, KNN, and Ridge.
    Uses target scaling and polynomial interactions for improved performance.
    """
    # Base estimators for the stack
    # SVR: Excellent for small datasets; slightly tuned C and epsilon for a tighter fit
    svr = SVR(kernel='rbf', C=12.0, epsilon=0.05, gamma='scale')
    
    # GradientBoosting: Captures non-linearities; slightly more estimators and lower learning rate
    gbr = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=3,
        random_state=42
    )
    
    # RandomForest: Provides a bagging-based perspective to complement boosting
    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=1
    )
    
    # KNN: Captures local patterns in the feature space
    knn = KNeighborsRegressor(n_neighbors=7, weights='distance')
    
    # RidgeCV: Robust linear baseline
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    
    # Define the stacking ensemble
    # Using RidgeCV as the final estimator with a broader alpha range for robust blending
    estimators = [
        ('svr', svr),
        ('gbr', gbr),
        ('rf', rf),
        ('knn', knn),
        ('ridge', ridge)
    ]
    
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Pipeline: Polynomial interactions -> Scaling -> Stacking
    # interaction_only=True keeps the feature space manageable (55 features for 10 inputs)
    regressor_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('scaler', StandardScaler()),
        ('regressor', stack)
    ])
    
    # Use TransformedTargetRegressor to scale the target variable (y)
    # This ensures the base learners are optimized on a standard scale
    model = TransformedTargetRegressor(
        regressor=regressor_pipeline,
        transformer=StandardScaler()
    )
    
    # Train the model on the provided training data
    model.fit(X_train, y_train)
    
    # Generate and return predictions for the test set
    return model.predict(X_test)
