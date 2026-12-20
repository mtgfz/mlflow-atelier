import mlflow
import mlflow.sklearn
import numpy as np

from utils_mlflow import load_config

cfg = load_config()
mlflow.set_tracking_uri("sqlite:///mlflow.db")

model_uri = f"models:/{cfg['mlflow']['model_name']}@{cfg['mlflow']['alias_prod']}"
model = mlflow.sklearn.load_model(model_uri)

donnee = np.array([[5.1, 3.5, 1.4, 0.2]])
pred = model.predict(donnee)
print(f" Inférence avec le modèle {cfg['mlflow']['alias_prod']} -> Classe : {pred[0]}")
