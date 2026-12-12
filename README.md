# AI305 – Saudi Arabia Used Cars: Price Prediction & Classification

**Team:** Abdullah Siddique · Anas Aljamil · Odai Alawadi — AI305 Introduction to Machine Learning, Fall 2026

Dataset: [Saudi Arabia Used Cars (Kaggle, turkibintalib)](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset), scraped from syarah.com.

## Repository layout
```
AI305_Project.ipynb        all code for Tasks 1–3 (executed, with outputs)
data/                      the dataset CSVs
figures/                   every plot produced by the notebook
results/                   result tables (CSV) for all models
models/                    saved best pipelines + model_info.json
app/app.py                 Task 4 – Flask API
Dockerfile                 container for the API
requirements.txt           packages needed by the API (used by Docker)
requirements-notebook.txt  extra packages to re-run the notebook
test_api.py                calls and tests both endpoints
```

## Results (held-out test set)
| Task | Best model | Score |
|---|---|---|
| Price regression | SVR (RBF) | MAE 13,006 SAR · RMSE 36,867 SAR · R² 0.805 |
| Gear_Type classification | Random Forest | accuracy 0.948 · macro-F1 0.891 |
| Options classification | Random Forest | accuracy 0.598 · macro-F1 0.585 |

## Re-run the notebook
```bash
pip install -r requirements-notebook.txt
jupyter notebook AI305_Project.ipynb
```

## Run the API with Docker (Task 4)
```bash
docker build -t car-api .
docker run -d --name car-api -p 5000:5000 car-api
python test_api.py              # calls /health, /predict/price, /predict/gear_type
docker logs car-api             # shows the container's logs
docker stop car-api && docker rm car-api
```

### Endpoints
`POST /predict/price` – body example:
```json
{"Make": "Toyota", "Type": "Land Cruiser", "Year": 2018, "Origin": "Saudi", "Color": "White",
 "Options": "Full", "Engine_Size": 5.7, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
 "Mileage": 95000, "Region": "Riyadh"}
```
`POST /predict/gear_type` – body example:
```json
{"Make": "Toyota", "Type": "Hilux", "Year": 2012, "Origin": "Saudi", "Options": "Standard",
 "Engine_Size": 2.7, "Fuel_Type": "Gas", "Mileage": 320000, "Price": 35000, "Negotiable": false}
```
Missing fields are allowed; the pipeline imputes them. With curl:
```bash
curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" \
     -d '{"Make":"Hyundai","Type":"Accent","Year":2016,"Mileage":180000,"Options":"Standard"}'
```

### Note on the model files
The model files are saved with joblib's xz compression to stay under GitHub's web-upload size limit; `joblib.load` reads them as usual.
The Options classifier (not used by the API) is split into two parts. Rebuild it before loading:
```bash
cat models/best_classifier_options.joblib.part0 models/best_classifier_options.joblib.part1 > models/best_classifier_options.joblib
```
