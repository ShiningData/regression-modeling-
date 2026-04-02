"""Model training: baseline, regularization, model zoo, hyperparameter tuning."""

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, KFold
from xgboost import XGBRegressor

from preprocessing import build_preprocessor

RANDOM_STATE = 42


def train_baseline(X_train, y_train, num_features, cat_features):
    """Train a plain Linear Regression baseline."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("regressor", LinearRegression()),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_ridge(X_train, y_train, num_features, cat_features, alpha=1.0):
    """Train a Ridge (L2) regression model."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("regressor", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_lasso(X_train, y_train, num_features, cat_features, alpha=1.0):
    """Train a Lasso (L1) regression model."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("regressor", Lasso(alpha=alpha, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_elasticnet(X_train, y_train, num_features, cat_features,
                     alpha=1.0, l1_ratio=0.5):
    """Train an ElasticNet regression model."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("regressor", ElasticNet(
            alpha=alpha, l1_ratio=l1_ratio, random_state=RANDOM_STATE,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_model_zoo(X_train, y_train, num_features, cat_features):
    """Train Random Forest, Gradient Boosting, and XGBoost regressors."""
    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200, learning_rate=0.1,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    fitted = {}
    for name, reg in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_features, cat_features)),
            ("regressor", reg),
        ])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    return fitted


def tune_xgboost(X_train, y_train, num_features, cat_features, n_iter=20):
    """RandomizedSearchCV on XGBoost regressor.

    Scoring uses neg_root_mean_squared_error (sklearn convention:
    higher = better, so the value is negative RMSE).
    """
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("regressor", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_dist = {
        "regressor__n_estimators": [100, 200, 300, 500],
        "regressor__max_depth": [3, 5, 7, 9],
        "regressor__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "regressor__subsample": [0.7, 0.8, 0.9, 1.0],
        "regressor__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "regressor__min_child_weight": [1, 3, 5],
    }

    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        pipe, param_dist, n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    search.fit(X_train, y_train)
    return search
