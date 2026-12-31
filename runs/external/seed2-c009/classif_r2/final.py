import numpy as np
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PowerTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust stacking ensemble classifier on the training data and returns 
    predictions for the test data.
    
    The ensemble combines models with diverse inductive biases:
    - RandomForest: Non-linear, tree-based ensemble.
    - SVC: Kernel-based margin maximization.
    - LDA: Probabilistic linear discriminant (effective for small N).
    - KNN: Instance-based local structure capture.
    """
    
    # Define the base estimators for the stacking ensemble
    # We use models that are generally robust to small sample sizes
    base_estimators = [
        ('rf', RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=4, random_state=42)),
        ('svc', SVC(C=0.8, kernel='rbf', probability=True, random_state=42)),
        ('lda', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
        ('knn', KNeighborsClassifier(n_neighbors=10, weights='distance'))
    ]
    
    # Define the stacking classifier
    # Using LogisticRegressionCV as the final_estimator allows for automatic 
    # tuning of the regularization parameter (C) to prevent overfitting the meta-features.
    clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegressionCV(cv=5, max_iter=2000, random_state=42),
        cv=5,
        n_jobs=1,
        passthrough=False
    )
    
    # Create a pipeline that includes feature transformation and the classifier.
    # PowerTransformer (Yeo-Johnson) is crucial here as it maps features to a 
    # more Gaussian-like distribution, which benefits LDA and SVC significantly.
    pipeline = Pipeline([
        ('transformer', PowerTransformer(method='yeo-johnson')),
        ('classifier', clf)
    ])
    
    # Fit the pipeline on the training data
    pipeline.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return pipeline.predict(X_test)
