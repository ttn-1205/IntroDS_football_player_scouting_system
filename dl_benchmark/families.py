"""Model constructors, bounded tuning candidates, and local checkpoint handling."""

import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC, SVR


FAMILIES = ("ols", "lasso", "ridge", "elastic_net", "svr", "random_forest", "catboost", "lgbm", "xgboost", "knn", "tabpfn", "tab_transformer")
BASELINES = ("baseline_prior", "baseline_context")


def tuning_candidates(family, classification):
    if family in {"ols", "baseline_prior", "baseline_context", "tabpfn"}:
        return [{}]
    if family in {"lasso", "ridge", "elastic_net"} and classification:
        return [{"C": 0.3}, {"C": 1.0}, {"C": 3.0, "balanced": True}]
    candidates = {
        "lasso": [{"alpha": value} for value in (0.004, 0.015, 0.04)],
        "ridge": [{"alpha": value} for value in (1.0, 10.0, 40.0)],
        "elastic_net": [{"alpha": 0.004, "l1_ratio": 0.25}, {"alpha": 0.015, "l1_ratio": 0.5}, {"alpha": 0.03, "l1_ratio": 0.75}],
        "svr": [{"C": 0.5}, {"C": 2.0}, {"C": 5.0, "balanced": True}],
        "random_forest": [{"max_depth": 5, "min_samples_leaf": 8}, {"max_depth": 9, "min_samples_leaf": 5},
                          {"max_depth": None, "min_samples_leaf": 10, "balanced": True}],
        "catboost": [{"depth": 4, "iterations": 220}, {"depth": 6, "iterations": 320}, {"depth": 5, "iterations": 260, "balanced": True}],
        "lgbm": [{"num_leaves": 7, "n_estimators": 180}, {"num_leaves": 15, "n_estimators": 260},
                 {"num_leaves": 23, "n_estimators": 220, "balanced": True}],
        "xgboost": [{"max_depth": 2, "n_estimators": 180}, {"max_depth": 4, "n_estimators": 280},
                    {"max_depth": 3, "n_estimators": 220, "balanced": True}],
        "knn": [{"n_neighbors": value} for value in (7, 17, 31)],
        "tab_transformer": [{"width": 16, "layers": 1, "dropout": 0.20, "lr": 0.001, "epochs": 35},
                            {"width": 32, "layers": 2, "dropout": 0.22, "lr": 0.0008, "epochs": 55},
                            {"width": 16, "layers": 2, "dropout": 0.3, "lr": 0.0008, "epochs": 45, "balanced": True}],
    }
    return candidates[family]


def tabpfn_checkpoint(classification, override=None):
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"TabPFN checkpoint does not exist: {path}")
        return path
    cached = Path(os.environ.get("APPDATA", str(Path.home() / ".cache"))) / "tabpfn"
    local = Path(__file__).resolve().parents[1] / "checkpoints" / "tabpfn"
    preferred = ("tabpfn-v2-classifier-finetuned-zk73skhh.ckpt", "tabpfn-v2-classifier-v2_default.ckpt",
                 "tabpfn-v2.5-classifier-v2.5_default.ckpt") if classification else (
                 "tabpfn-v2-regressor.ckpt", "tabpfn-v2-regressor-v2_default.ckpt", "tabpfn-v2.5-regressor-v2.5_default.ckpt")
    common = ("tabpfn-v3.5-fast-20260909.safetensors", "tabpfn-v3.5-20260909.safetensors")
    directories = (local, Path(os.environ["TABPFN_MODEL_CACHE_DIR"]) if "TABPFN_MODEL_CACHE_DIR" in os.environ else cached, cached)
    for directory in directories:
        for name in (*preferred, *common):
            full = directory / name
            if full.is_file():
                return full.resolve()
    purpose = "classifier" if classification else "regressor"
    raise FileNotFoundError(f"No local official TabPFN {purpose} checkpoint was found. Supply a checkpoint path.")


class TabPFNModel:
    def __init__(self, categorical, numeric, classification, seed, device, checkpoint):
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        self.transformer = ColumnTransformer([
            ("number", "passthrough", list(numeric)),
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), list(categorical)),
        ])
        estimator = TabPFNClassifier if classification else TabPFNRegressor
        self.estimator = estimator(model_path=str(checkpoint), device=device, n_estimators=4, random_state=seed,
                                   categorical_features_indices=list(range(len(numeric), len(numeric) + len(categorical))))

    def fit(self, frame, target):
        self.estimator.fit(self.transformer.fit_transform(frame), target)
        return self

    def predict_proba(self, frame):
        return self.estimator.predict_proba(self.transformer.transform(frame))

    def predict(self, frame):
        return self.estimator.predict(self.transformer.transform(frame))

    def save(self, directory):
        from tabpfn.model_loading import save_fitted_tabpfn_model

        save_fitted_tabpfn_model(self.estimator, directory / "model.tabpfn_fit")
        joblib.dump(self.transformer, directory / "preprocessing.joblib", compress=3)

    def restore(self, directory):
        from tabpfn.model_loading import load_fitted_tabpfn_model

        self.estimator = load_fitted_tabpfn_model(directory / "model.tabpfn_fit", device=self.estimator.device)
        self.transformer = joblib.load(directory / "preprocessing.joblib")


def _standard_features(categorical, numeric, scaled=True, drop=None):
    number_steps = [SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True)]
    if scaled:
        number_steps.append(StandardScaler())
    transformations = [("numeric", make_pipeline(*number_steps), list(numeric)),
                       ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=drop), list(categorical))]
    return ColumnTransformer(transformations)


def build_model(family, classification, numeric, categorical, candidate, seed, jobs, device, checkpoint=None,
                binary_regressors=False, positive_weight=1.0):
    params = dict(candidate)
    balanced = bool(params.pop("balanced", False))
    class_weight = "balanced" if balanced else None
    if family == "baseline_prior":
        return DummyClassifier(strategy="prior") if classification else DummyRegressor(strategy="median")
    if family == "baseline_context":
        estimator = LogisticRegression(C=0.25, max_iter=2000) if classification else Ridge(alpha=10)
        return make_pipeline(_standard_features(categorical, ()), estimator)
    if family == "tabpfn":
        return TabPFNModel(categorical, numeric, classification, seed, device, tabpfn_checkpoint(classification, checkpoint))
    if family == "tab_transformer":
        from .tab_transformer import TabTransformerModel

        return TabTransformerModel(categorical, numeric, classification, candidate, seed, device)
    if family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        estimator = CatBoostClassifier if classification else CatBoostRegressor
        extra = {"auto_class_weights": "Balanced"} if classification and balanced else {}
        return estimator(**params, **extra, learning_rate=0.045, random_seed=seed, thread_count=jobs,
                         verbose=False, allow_writing_files=False, cat_features=list(categorical))
    if family == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        estimator = LGBMClassifier if classification else LGBMRegressor
        extra = {"class_weight": class_weight} if classification else {}
        model = estimator(**params, **extra, learning_rate=0.045, random_state=seed, n_jobs=jobs,
                          min_child_samples=18, verbosity=-1, force_col_wise=True, deterministic=True)
    elif family == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        estimator = XGBClassifier if classification else XGBRegressor
        extra = {"scale_pos_weight": positive_weight} if classification and balanced else {}
        model = estimator(**params, **extra, n_jobs=jobs, random_state=seed, tree_method="hist", learning_rate=0.04,
                          min_child_weight=6, reg_lambda=4.0, subsample=0.9, colsample_bytree=0.9)
    elif family == "random_forest":
        estimator = RandomForestClassifier if classification else RandomForestRegressor
        extra = {"class_weight": class_weight} if classification else {}
        model = estimator(**params, **extra, n_estimators=240, random_state=seed, n_jobs=jobs)
    elif family == "knn":
        estimator = KNeighborsClassifier if classification else KNeighborsRegressor
        model = estimator(**params, weights="distance", n_jobs=jobs)
    elif family == "svr":
        model = (SVC(**params, probability=True, class_weight=class_weight, random_state=seed)
                 if classification and not binary_regressors else SVR(**params, epsilon=0.07))
    elif classification and not binary_regressors:
        mix = {"ols": 0.0, "ridge": 0.0, "lasso": 1.0, "elastic_net": 0.5}[family]
        if family == "ols":
            params["C"] = np.inf
        model = LogisticRegression(**params, l1_ratio=mix, solver="saga" if mix else "lbfgs",
                                   max_iter=6000, tol=1e-4, class_weight=class_weight, random_state=seed)
    else:
        estimator = {"ols": LinearRegression, "lasso": Lasso, "ridge": Ridge, "elastic_net": ElasticNet}[family]
        if classification and binary_regressors:
            c = params.pop("C", None)
            if c is not None:
                if family == "ridge":
                    params["alpha"] = 1 / c
                else:
                    params["alpha"] = 0.015 / c
                    if family == "elastic_net":
                        params["l1_ratio"] = 0.5
        if family in {"lasso", "elastic_net"}:
            params["max_iter"] = 10000
        model = estimator(**params)
    scaled = family not in {"random_forest", "lgbm", "xgboost"}
    features = _standard_features(categorical, numeric, scaled=scaled, drop="first" if family == "ols" else None)
    return make_pipeline(features, model)


def score_model(model, frame, classification):
    if classification and hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(frame))[:, 1]
    return np.asarray(model.predict(frame), dtype=float)
