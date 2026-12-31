import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Define base learners with diversity in mind
    # 1. Gradient Boosting (Histogram-based is fast and robust)
    hgb = HistGradientBoostingRegressor(
        max_iter=200, 
        max_depth=5, 
        learning_rate=0.05, 
        l2_regularization=1.5,
        random_state=42
    )
    
    # 2. Extra Trees (Often better than Random Forest on small noisy datasets)
    et = ExtraTreesRegressor(
        n_estimators=300, 
        max_depth=10, 
        min_samples_leaf=2, 
        random_state=42,
        n_jobs=1
    )
    
    # 3. Support Vector Regression (Effective in high-dimensional spaces)
    svr = make_pipeline(
        StandardScaler(), 
        SVR(C=20.0, epsilon=0.05, gamma='scale')
    )
    
    # 4. Multi-layer Perceptron (Captures non-linearities)
    mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32), 
            activation='relu', 
            solver='adam', 
            alpha=0.1, 
            max_iter=1000, 
            random_state=42
        )
    )
    
    # 5. Ridge Regression (Linear baseline)
    ridge = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # Define the stacking ensemble
    estimators = [
        ('hgb', hgb),
        ('et', et),
        ('svr', svr),
        ('mlp', mlp),
        ('ridge', ridge)
    ]
    
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap in TransformedTargetRegressor to scale the target variable
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit and predict
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return predictions
