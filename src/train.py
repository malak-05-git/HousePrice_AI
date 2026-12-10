import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "house_prices.csv"
PARAMS_PATH = ROOT / "params.yaml"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "metrics"
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "HousePrice-AI"


def compute_md5(file_path: Path) -> str:
    """Calcule l'empreinte MD5 d'un fichier."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit(repo_dir: Path) -> str:
    """Retourne le hash du commit Git courant ou 'uncommitted' si absent."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "uncommitted"


def build_estimator(params: dict) -> tuple:
    """Construit l'estimateur scikit-learn et le dictionnaire de paramètres à logger."""
    model_type = params.get("model_type")
    random_state = int(params["random_state"])
    if model_type == "linear":
        estimator = LinearRegression()
        model_params = {
            "model_type": "linear",
            "random_state": random_state,
        }
    elif model_type == "random_forest":
        n_estimators = int(params["n_estimators"])
        max_depth = int(params["max_depth"])
        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        model_params = {
            "model_type": "random_forest",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": random_state,
        }
    else:
        raise ValueError("model_type doit être 'linear' ou 'random_forest'")
    return estimator, model_params


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    MODEL_DIR.mkdir(exist_ok=True)
    METRICS_DIR.mkdir(exist_ok=True)

    if not PARAMS_PATH.exists():
        print(f"Erreur : fichier de paramètres introuvable : {PARAMS_PATH}", file=sys.stderr)
        return 2
    if not DATA.exists():
        print(f"Erreur : dataset introuvable : {DATA}", file=sys.stderr)
        return 2

    try:
        with open(PARAMS_PATH, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        if not isinstance(params, dict):
            raise ValueError("params.yaml est vide ou invalide.")

        df = pd.read_csv(DATA)
        target = "price_mad"
        if target not in df.columns:
            raise ValueError(f"Colonne cible '{target}' absente du dataset.")

        numeric_features = [
            "area_m2",
            "bedrooms",
            "bathrooms",
            "age_years",
            "distance_center_km",
        ]
        categorical_features = ["neighborhood"]
        missing_cols = [c for c in numeric_features + categorical_features if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Colonnes explicatives manquantes : {missing_cols}")

        X = df.drop(columns=[target])
        y = df[target]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocessor = ColumnTransformer([
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ])

        estimator, model_params = build_estimator(params)
        test_size = float(params["test_size"])
        random_state = int(params["random_state"])
    except (ValueError, KeyError, TypeError, pd.errors.EmptyDataError) as exc:
        print(f"Erreur de configuration ou de données : {exc}", file=sys.stderr)
        return 2

    model = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    dataset_md5 = compute_md5(DATA)
    git_commit = get_git_commit(ROOT)

    # Le serveur MLflow doit être lancé dans un autre terminal.
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)

        with mlflow.start_run() as run:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = float(mean_absolute_error(y_test, predictions))
            rmse = float(mean_squared_error(y_test, predictions) ** 0.5)
            r2 = float(r2_score(y_test, predictions))

            mlflow.log_params(model_params)
            mlflow.log_param("test_size", test_size)
            mlflow.log_param("dataset_rows", len(df))
            mlflow.log_metric("mae_mad", mae)
            mlflow.log_metric("rmse_mad", rmse)
            mlflow.log_metric("r2", r2)
            mlflow.set_tag("project", "HousePrice-AI")
            mlflow.set_tag("dataset", "data/raw/house_prices.csv")
            mlflow.set_tag("dataset_md5", dataset_md5)
            mlflow.set_tag("git_commit", git_commit)

            mlflow.sklearn.log_model(
                model,
                name="houseprice_model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                ],
            )
            joblib.dump(model, MODEL_DIR / "model.joblib")

            metrics = {
                "mae_mad": round(mae, 2),
                "rmse_mad": round(rmse, 2),
                "r2": round(r2, 4),
                "run_id": run.info.run_id,
                "model_type": params["model_type"],
                "dataset_md5": dataset_md5,
            }
            with open(METRICS_DIR / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=4)

            print("Entraînement terminé.")
            print(json.dumps(metrics, indent=4))
    except MlflowException as exc:
        print(
            f"Erreur MLflow (vérifiez que le serveur tourne sur {TRACKING_URI}) : {exc}",
            file=sys.stderr,
        )
        return 3
    except Exception as exc:
        print(f"Erreur inattendue lors de l'entraînement : {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
