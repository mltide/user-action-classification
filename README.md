# Binary Classification Pipeline for Target Action Prediction  

## Abstract  

This project presents a production-ready machine learning system for predicting whether a website user will perform a predefined target action during a session. The system integrates structured data preprocessing, feature engineering, model training, and inference deployment through a REST API implemented with FastAPI. The final model is encapsulated within a serialized pipeline to ensure reproducibility, consistency, and deployment stability.  

## Problem Statement  

The objective of the project is to construct a binary classification model that predicts the probability of a user performing at least one predefined target action during a web session.  

The prediction task is formulated as a supervised learning problem based on session-level and behavioral interaction data.  

### Target Events  

The following events are treated as positive class indicators:  

- `sub_car_claim_click`  
- `sub_car_claim_submit_click`  
- `sub_open_dialog_click`  
- `sub_custom_question_submit_click`  
- `sub_call_number_click`  
- `sub_callback_submit_click`  
- `sub_submit_success`  
- `sub_car_request_submit_click`  

If at least one of the above events occurs within a session, the target variable is assigned the value 1; otherwise, 0.  

## Project Architecture  

The project follows a modular structure:  

```
project/
│
├── README.md                           # Project documentation
├── main.py                             # FastAPI service for predicting target actions
│
├── data/                               # Folder with dataset
│   ├── ga_hits.csv                     # User activity data
│   ├── ga_sessions.csv                 # User session data
│   └── ga_prepared.csv                 # Preprocessed data
│
├── model/                              # Folder with serialized pipeline
│   └── predict_action_pipeline.pkl     # Serialized data processing and model training pipeline
│
├── notebooks/                          # Folder with notebooks
│   └── eda.ipynb                       # Notebook with exploratory data analysis
│
└── src/                                # Folder with pipeline
    └── pipeline.py                     # Data processing and model training pipeline
```

## Component Description  

### `main.py`

Production-ready FastAPI application exposing model inference endpoints.

Endpoints:

- `GET/status` - service health check  
- `GET/version` - model metadata retrieval  
- `POST/predict` - inference endpoint  

The service loads the serialized pipeline at startup and performs prediction in real time.  

### `data/`

- `ga_sessions.csv` - session-level data (UTM parameters, device characteristics, geo attributes)
- `ga_hits.csv` - event-level data (hit and event parameters)
- `ga_prepared.csv` - processed data (aggregated, cleaned, and feature-engineered dataset used for modeling)

### `model/predict_action_pipeline.pkl`

Serialized pipeline containing:

- Full preprocessing  
- Final selected classifier
- Model metadata (version, author, training timestamp, ROC-AUC score, model type)

Serialization is performed using `dill`.

### `notebooks/eda.ipynb`

Exploratory Data Analysis and preliminary modeling notebook containing:

- Data Preparation
- Feature Engineering
- Modelling and Evaluation

This notebook supports analytical transparency and model justification.

### `src/pipeline.py`

Implements the end-to-end training workflow:

- Merges session and event data, constructs binary target
- Cleans categorical and numerical features
- Generates temporal, traffic, device, and resolution-based features
- Removal of non-informative and redundant features
- Applies type-specific preprocessing (numerical scaling, categorical one-hot encoding)
- Evaluates multiple classifiers (Random Forest, Logistic Regression, MLP) using 5-fold ROC-AUC
- Selects the best model, refits on the full dataset, and serializes the final pipeline

All transformations and the classifier are encapsulated in a single scikit-learn pipeline to ensure reproducibility and inference consistency.

## Modeling Approach

### Algorithms Evaluated

The following classifiers were evaluated:

- Random Forest
- Logistic Regression
- MLP Classifier

### Evaluation Metric

The primary evaluation metric is **ROC-AUC**, chosen due to class imbalance and the need for threshold-independent performance assessment.

### Data Processing Strategy

Data processing strategy include:

- Detection and handling of duplicates and missing values
- Detection and handling anomalies, outliers and non-informative values
- Construction of new features
- Removal of redundant features
- Numerical standardization
- Categorical encoding

The final selected model (MLP Classifier) demonstrated superior ROC-AUC performance.

## Requirements  

- Python 3.8+  
- pandas  
- scikit-learn  
- dill  
- fastapi  
- uvicorn  
- pydantic

## Installation and Deployment 

### 1. Dependency Installation

Install dependencies:

```bash
pip install pandas scikit-learn dill fastapi uvicorn pydantic
```

The use of an isolated virtual environment (e.g., venv or conda) is strongly recommended to ensure reproducibility and dependency control.  

### 2. Model Training (Optional)

To retrain the model:

```bash
python src/pipeline.py
```

The trained pipeline will be serialized to:  

model/predict_action_pipeline.pkl 

### 3. Launching the Web Service

Open a terminal (e.g., Anaconda Prompt or PowerShell).
Navigate to the project root directory:

```bash
cd path/to/project
```

Activate the virtual environment containing the required dependencies:

```bash
conda activate <environment_name>
```

Start the FastAPI application:

```bash
uvicorn main:app --reload
```

Verify service availability by accessing: http://127.0.0.1:8000

### 4. API Testing

The API can be tested using Postman, curl, or any HTTP client.

#### Health Check

```
GET http://127.0.0.1:8000/status
```

#### Model Metadata

```
GET http://127.0.0.1:8000/version
```

#### Prediction Request

```
POST http://127.0.0.1:8000/predict
Content-Type: application/json
   
    {
        "session_id": "9055434745589932991.1637753792.1637753792",
        "client_id": "2108382700.1637753791",
        "visit_date": "2021-11-24",
        "visit_time": "14:36:32",
        "visit_number": 1,
        "utm_source": "google",
        "utm_medium": "cpc",
        "utm_campaign": "test_campaign",
        "utm_adcontent": "test_ad",
        "utm_keyword": "test_keyword",
        "device_category": "desktop",
        "device_os": "Windows",
        "device_brand": "HP",
        "device_model": "Pavilion",
        "device_screen_resolution": "1920x1080",
        "device_browser": "Chrome",
        "geo_country": "Russia",
        "geo_city": "Moscow"
   }
```

## API Response Format  

### GET /status

```json
"I'm OK"
```

### GET /version

```json
{
    "name": "Pipeline for binary classification",
    "author": "Sergey Skrebtsov",
    "version": 1,
    "date": "2025-06-18T13:19:38.400523",
    "type": "MLPClassifier",
    "roc_auc": 0.673244902457106
}
```  

### POST /predict

```json
{
    "session_id": "9055434745589932991.1637753792.1637753792",
    "client_id": "2108382700.1637753791",
    "predict": 0,
    "explain": "The target action will not be performed"
}
```

## Author

https://github.com/mltide

## License

This project was developed for educational and research purposes.