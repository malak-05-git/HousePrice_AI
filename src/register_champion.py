import sys
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "HousePrice-AI"
MODEL_NAME = "HousePriceRegressor"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        client = MlflowClient(tracking_uri=TRACKING_URI)

        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            raise RuntimeError("Expérience introuvable. Exécutez d'abord src/train.py.")

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["metrics.rmse_mad ASC"],
            max_results=50,
        )
        valid_runs = [r for r in runs if "rmse_mad" in r.data.metrics]
        if not valid_runs:
            raise RuntimeError("Aucun Run valide avec la métrique rmse_mad trouvé.")

        best_run = min(valid_runs, key=lambda r: r.data.metrics["rmse_mad"])
        best_run_id = best_run.info.run_id
        best_rmse = best_run.data.metrics["rmse_mad"]

        # Réutiliser une version existante si ce Run ID est déjà enregistré (idempotence).
        existing_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        matching = [mv for mv in existing_versions if mv.run_id == best_run_id]

        if matching:
            version = str(max(matching, key=lambda mv: int(mv.version)).version)
        else:
            model_uri = f"runs:/{best_run_id}/houseprice_model"
            registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
            version = str(registered.version)

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=version,
        )

        print(f"Run ID : {best_run_id}")
        print(f"Meilleur rmse_mad : {best_rmse:.2f}")
        print(f"Modèle enregistré : {MODEL_NAME}, version {version}")
        print(f"Alias : champion -> version {version}")
        return 0
    except (RuntimeError, MlflowException) as exc:
        print(f"Erreur lors de l'enregistrement du champion : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
