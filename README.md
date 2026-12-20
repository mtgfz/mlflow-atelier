# MLflow atelier

Iris + RandomForest: tracking, packaging, Model Registry, aliases (@Champion), inference.

```powershell
py -3.11 -m venv venv
. .\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
foreach ($pair in '5 2','50 5','200 10','30 4','100 8','20 3') {
    $params = $pair.Split(' ')
    python atelier_decouverte.py @params
}
python atelier_mlflow.py          # config-driven training + Champion alias
python tester_prediction.py       # loads models:/ClassifieurIris@Champion
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
