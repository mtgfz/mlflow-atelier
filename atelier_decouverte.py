"""Atelier MLflow - first sandbox script (tracking, packaging, registry, load).

Usage: python atelier_decouverte.py [n_estimators] [max_depth]
"""
import sys

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 10
max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 3

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Atelier_Decouverte")

with mlflow.start_run():
    mlflow.set_tag("auteur", "Fatima-Ezzahrae")
    mlflow.set_tag("environnement", "dev")
    mlflow.set_tag("algorithme", "RandomForest")
    mlflow.set_tag("framework", "sklearn")

    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(
        clf,
        name="model_rf",
        # The forest was fitted locally in this run.
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        registered_model_name="ClassifieurIris",
    )
    print(f"Run terminé ! n_estimators={n_estimators}, max_depth={max_depth} => Accuracy: {acc:.4f}")

print("\n Test de chargement du modèle depuis MLflow...")
loaded = mlflow.sklearn.load_model("models:/ClassifieurIris/latest")
pred = loaded.predict(np.array([[5.1, 3.5, 1.4, 0.2]]))
print(f" Classe prédite par le modèle rechargé : {pred[0]}")
