import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from utils_mlflow import load_config, promote_model_to_champion

# 1. Config
cfg = load_config()

# 2. Data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=cfg["data"]["test_size"],
    random_state=cfg["data"]["random_seed"],
)

# 3. MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
# mlflow.autolog()  # optional

with mlflow.start_run():
    mlflow.set_tag("auteur", "Fatima-Ezzahrae")
    mlflow.set_tag("environnement", "dev")
    mlflow.set_tag("algorithme", "RandomForest")
    mlflow.set_tag("framework", "sklearn")

    mlflow.log_params(cfg["data"])
    mlflow.log_params(cfg["model"])

    clf = RandomForestClassifier(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        random_state=cfg["data"]["random_seed"],
    )
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    mlflow.log_metric("accuracy", acc)

    plt.figure()
    plt.bar(range(X.shape[1]), clf.feature_importances_)
    plt.savefig("feature_importance.png")
    plt.close()
    mlflow.log_artifact("feature_importance.png")
    os.remove("feature_importance.png")

    mlflow.sklearn.log_model(
        sk_model=clf,
        name="model_rf",
        # The forest was fitted locally in this run.
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        registered_model_name=cfg["mlflow"]["model_name"],
    )
    print(f" Entraînement et enregistrement terminés. Accuracy={acc:.4f}")

# 4. Promote latest version to Champion
promote_model_to_champion(
    model_name=cfg["mlflow"]["model_name"], alias=cfg["mlflow"]["alias_prod"]
)
