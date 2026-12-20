import yaml
from mlflow.tracking import MlflowClient


def load_config(config_path="config.yaml"):
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def promote_model_to_champion(model_name, alias="Champion"):
    """Point the alias (e.g. Champion) to the most recent registered version."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        print(f"Aucune version trouvée pour {model_name}")
        return
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(
        name=model_name, alias=alias, version=latest.version
    )
    print(f" Modèle {model_name} (v{latest.version}) est désormais '{alias}' !")
