import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import RobustScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingRegressor ensemble with target transformation 
    to maximize R^2 score on a small tabular dataset.
    """
    # Define diverse base estimators. 
    # We use models that handle small datasets well (SVR, KernelRidge, Ridge, KNN) 
    # and ensemble methods (GBR, ET) for capturing complex interactions.
    # RobustScaler is used for models sensitive to feature scaling to handle potential outliers.
    estimators = [
        ('gbr', GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            min_samples_leaf=7,
            subsample=0.7,
            random_state=42
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1
        )),
        ('svr', make_pipeline(
            RobustScaler(), 
            SVR(C=20.0, epsilon=0.02, kernel='rbf', gamma='scale')
        )),
        ('krr', make_pipeline(
            RobustScaler(),
            KernelRidge(alpha=0.8, kernel='rbf')
        )),
        ('poly_ridge', make_pipeline(
            RobustScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            RidgeCV(alphas=np.logspace(-3, 3, 10))
        )),
        ('knn', make_pipeline(
            RobustScaler(),
            KNeighborsRegressor(n_neighbors=7, weights='distance')
        ))
    ]
    
    # Use ElasticNetCV as the final aggregator. 
    # It combines L1 and L2 penalties, providing a more flexible regularization 
    # than RidgeCV when blending the base model outputs.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor.
    # PowerTransformer (Yeo-Johnson) helps normalize the target distribution,
    # which can significantly improve the performance of linear meta-regressors.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate and return predictions for the test set
    return model.predict(X_test)
