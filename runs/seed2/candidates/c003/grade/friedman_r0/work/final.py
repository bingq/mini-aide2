import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import PowerTransformer, SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor ensemble using ExtraTrees, GPR, SVR, 
    and Spline-based Ridge, with feature power transformation and an ElasticNet meta-learner.
    """
    
    # 1. Ridge with Spline Features: Captures non-linear trends smoothly.
    # Splines provide local flexibility while remaining more stable than high-degree polynomials.
    spline_ridge = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        SplineTransformer(n_knots=5, degree=3, include_bias=False, knots='quantile'),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # 2. ExtraTreesRegressor: Robust ensemble of trees.
    # Using max_features=0.7 increases diversity compared to 1.0, helping the stack.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=1
    )
    
    # 3. SVR: Kernel-based model.
    # PowerTransformer is effective for SVR to normalize input distributions.
    svr = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        SVR(C=25.0, epsilon=0.01, gamma='scale')
    )
    
    # 4. Gaussian Process Regressor: Excellent for small datasets.
    # ConstantKernel * RBF handles function variance/smoothness, WhiteKernel handles noise.
    gpr_kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * 
                  RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + 
                  WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1)))
    gpr = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=10, random_state=42)
    )
    
    # 5. KNN: Captures local similarity patterns.
    # Increased n_neighbors slightly to 8 for better smoothing on this small dataset.
    knn = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        KNeighborsRegressor(n_neighbors=8, weights='distance')
    )
    
    base_learners = [
        ('spline_ridge', spline_ridge),
        ('et', et),
        ('svr', svr),
        ('gpr', gpr),
        ('knn', knn)
    ]
    
    # StackingRegressor with passthrough=True allows the meta-learner to see 
    # both the base model predictions and the original features.
    # ElasticNetCV is used as the meta-learner to balance L1 (sparsity) and L2 (stability).
    final_meta = make_pipeline(
        StandardScaler(),
        ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5, random_state=42)
    )
    
    stack = StackingRegressor(
        estimators=base_learners,
        final_estimator=final_meta,
        cv=5,
        passthrough=True,
        n_jobs=1
    )
    
    # Fit the ensemble on the training data
    stack.fit(X_train, y_train)
    
    # Generate and return predictions for the test set
    return stack.predict(X_test)
