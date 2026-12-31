import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, StackingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust StackingClassifier ensemble with feature engineering
    and selection optimized for small numeric datasets.
    """
    
    # 1. ExtraTreesClassifier: Excellent for low-noise numeric data.
    et = ExtraTreesClassifier(
        n_estimators=300, 
        max_depth=10, 
        min_samples_split=5, 
        random_state=42
    )
    
    # 2. SVC: Good at finding global boundaries in small datasets.
    svc = SVC(
        C=1.0, 
        kernel='rbf', 
        probability=True, 
        random_state=42
    )
    
    # 3. HistGradientBoostingClassifier: Modern boosting for tabular data.
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
    
    # Define the stacking ensemble
    estimators = [
        ('et', et),
        ('svc', svc),
        ('hgb', hgb)
    ]
    
    # Meta-learner: LogisticRegressionCV to find optimal weights for base learners.
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegressionCV(
            cv=5, 
            max_iter=1000, 
            random_state=42
        ),
        cv=5,
        n_jobs=1,
        stack_method='predict_proba'
    )
    
    # Feature Engineering Pipeline:
    # - StandardScaler: Normalize features to mean 0, variance 1.
    # - PolynomialFeatures: Generate interaction terms between features.
    # - SelectFromModel: Use ExtraTrees to select the most impactful features.
    # - StackingClassifier: Final ensemble.
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('feature_selection', SelectFromModel(
            ExtraTreesClassifier(n_estimators=100, random_state=42),
            threshold='median'
        )),
        ('classifier', stack)
    ])
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate and return predictions for the test set
    return model.predict(X_test)
