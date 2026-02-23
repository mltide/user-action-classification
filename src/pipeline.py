import re
from datetime import datetime
from pathlib import Path

import dill
import pandas as pd
from pandas import DataFrame, Series

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'model'

def processing_passes(data: DataFrame) -> DataFrame:
    """
    Missing Value Handling Procedure.

    Parameters
    data: input dataset.

    Returns
    Dataset after missing value treatment.
    """
    data_copy = data.copy()

    os_to_brand = {
        'Android': 'Samsung',
        'iOS': 'Apple',
        'Macintosh': 'Apple',
        'Windows': 'Microsoft',
        'Windows Phone': 'Microsoft',
        'Linux': 'Other',
        'Chrome OS': 'Google',
        'BlackBerry': 'BlackBerry',
        'Tizen': 'Samsung',
        'Samsung': 'Samsung',
        'Firefox OS': 'Other',
        'Nokia': 'Nokia'
        }

    # Imputation of missing values in the device_brand feature using device_os
    data_copy.loc[data_copy['device_brand'].isnull(), 'device_brand'] = (data_copy.loc[data_copy['device_brand'].isnull(), 'device_os'].map(os_to_brand))
    data_copy['device_brand'] = data_copy['device_brand'].fillna('other')

    # Imputation of missing values in utm_adcontent, utm_campaign, and utm_source features
    for column in ['utm_adcontent', 'utm_campaign', 'utm_source']:
        if column in data_copy.columns:
            mode = data_copy[column].mode(dropna = True)[0]
            data_copy[column] = data_copy[column].fillna(mode)
    
    # Removal of features containing a large proportion of missing values
    data_copy = data_copy.drop(['device_model', 'device_os', 'utm_keyword'], axis = 1)

    return data_copy

def processing_outliers(data: DataFrame) -> DataFrame:
    """
    Treatment of Outliers, Anomalous, and Non-informative Values.

    Parameters
    data: input dataset.

    Returns
    Dataset after categorical normalization and filtering.
    """
    data_copy = data.copy()

    uninformative_values = ['(not set)', '(none)', 'not set', 'none', 'null', 'unknown', '', '-', '--']
    
    categorical_columns = [
        'utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent',
        'device_category', 'device_brand', 'device_screen_resolution', 'device_browser',
        'geo_country', 'geo_city'
        ]

    # Normalization of categorical features (excluding those previously processed in main)
    for column in categorical_columns:
        if column not in ['device_screen_resolution', 'device_browser', 'geo_country', 'geo_city']:
            data_copy[column] = data_copy[column].astype(str).str.strip().str.lower()

    # Replacement of non-informative values (restricted to utm_medium and device_brand features)
    for column in ['utm_medium', 'device_brand']:
        if column in data_copy.columns:
            data_copy[column] = data_copy[column].where(~data_copy[column].isin(uninformative_values), 'other')

    return data_copy

def create_features(data: DataFrame) -> DataFrame:
    """
    Construction of New Features.

    Parameters
    data: input dataset.

    Returns
    Dataset enriched with engineered features.
    """
    data_copy = data.copy()

    # Aggregation function for rare categories
    def aggregate_rare_categories(df: DataFrame, column: str, threshold: float = 0.01) -> Series:
        """
        Aggregates infrequent categorical levels into a unified 'other' category.

        Parameters
        df: input dataset.
        column: name of the categorical feature.
        threshold: minimum relative frequency required to retain a category.

        Returns
        Transformed categorical feature with rare levels aggregated.
        """
        freq = df[column].value_counts(normalize = True)
        common_values = freq[freq >= threshold].index
        return df[column].where(df[column].isin(common_values), 'other')
    
    # Derivation of the part_of_day feature
    def part_of_day(hour: int) -> str:
        """
        Maps hour of day to a categorical time period.

        Parameters
        hour: hour value in 24-hour format.

        Returns
        Corresponding part of day category.
        """
        if 6 <= hour < 12:
            return 'morning'
        elif 12 <= hour < 17:
            return 'day'
        elif 17 <= hour < 22:
            return 'evening'
        else:
            return 'night'
    
    # Text normalization procedure for the device_browser feature
    def preprocess_device_browser(value: str) -> str:
        """
        Normalizes textual representations of device browser identifiers.

        The function removes version numbers, parenthetical fragments,
        platform-specific markers, non-alphanumeric characters, and redundant whitespace.

        Parameters
        value: raw device browser string.

        Returns
        Cleaned and normalized browser identifier.
        """
        value = value.strip()
        value = re.sub(r'\s*\(.*?\)', '', value)
        value = re.sub(r'\s+\d+(\.\d+)*', '', value)
        value = re.sub(r'\s+android', '', value)
        value = re.sub(r'[^a-z0-9\s]', '', value)
        value = re.sub(r'\s+', ' ', value)
        return value
    
    # Extraction features from device_screen_resolution
    def extract_screen_features(resolution: str) -> Series:
        """
        Extracts numerical and categorical features from screen resolution.

        The function parses resolution values formatted as 'width x height',
        computes pixel area, and assigns a categorical resolution class.

        Parameters
        resolution: screen resolution string in 'width x height' format.

        Returns
        width
        height
        resolution_category
        """
        width_str, height_str = resolution.lower().split('x')
        width = int(width_str.strip())
        height = int(height_str.strip())

        area = width * height

        if area < 800000:
            resolution_category = 'low'
        elif area >= 800000 and area < 2000000:
            resolution_category = 'medium'
        else:
            resolution_category = 'high'

        return pd.Series({
            'width': width,
            'height': height,
            'resolution_category': resolution_category
        })
  
    # Conversion of date features to appropriate data types
    data_copy['visit_date'] = pd.to_datetime(data_copy['visit_date'], format = '%Y-%m-%d', utc = True, errors = 'coerce')
    data_copy['visit_time'] = pd.to_datetime(data_copy['visit_time'], format = '%H:%M:%S', utc = True, errors = 'coerce')

    # Extraction of temporal features from visit_date and visit_time
    data_copy['month'] = data_copy['visit_date'].dt.month
    data_copy['dayofweek'] = data_copy['visit_date'].dt.dayofweek
    data_copy['hour'] = data_copy['visit_time'].dt.hour
    data_copy['is_weekend'] = data_copy['dayofweek'].isin([5, 6]).astype(int)
    data_copy['part_of_day'] = data_copy['hour'].apply(part_of_day)
    
    # Processing of utm_* features
    utm_columns = ['utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent']
    for column in utm_columns:
        data_copy[column + '_agg'] = aggregate_rare_categories(data_copy, column)

    # Derivation of the is_paid_traffic feature
    paid_mediums = [
        'banner', 'cpc', 'cpm', 'cpv', 'cpa',
        'smartbanner', 'blogger_channel', 'blogger_stories', 'blogger_header',
        'post', 'smm', 'vk_smm', 'fb_smm', 'ok_smm',
        'yandex_cpc', 'google_cpc', 'app',
        'promo_sber', 'promo_sbol', 'static', 'article',
        'web_polka', 'main_polka', 'catalogue'
        ]
    
    data_copy['is_paid_traffic'] = data_copy['utm_medium'].apply(lambda x: 1 if x in paid_mediums else 0)

    # Processing of device_* features
    data_copy['device_browser'] = data_copy['device_browser'].apply(preprocess_device_browser)

    device_columns = ['device_category', 'device_brand', 'device_browser']
    for column in device_columns:
        data_copy[column + '_agg'] = aggregate_rare_categories(data_copy, column)

    # Derivation of width, height, and resolution_category features
    data_copy[['width', 'height', 'resolution_category']] = data_copy['device_screen_resolution'].apply(extract_screen_features)

    # Processing of geo_* features
    geo_columns = ['geo_country', 'geo_city']
    for column in geo_columns:
        data_copy[column + '_agg'] = aggregate_rare_categories(data_copy, column)

    return data_copy

def drop_features(data: DataFrame) -> DataFrame:
    """
    Removal of Redundant Features.

    Parameters
    data: input dataset.

    Returns
    Dataset after removal of redundant columns.
    """
    data_copy = data.copy()

    columns_to_drop = ['session_id', 'client_id', 'visit_date', 'visit_time',
                       'utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent',
                       'device_category', 'device_brand', 'device_screen_resolution', 'device_browser',
                       'geo_country', 'geo_city'
                       ]
    
    data_copy = data_copy.drop(columns = columns_to_drop, axis = 1)

    return data_copy

def main() -> None:
    """Model training, evaluation, and serialization procedure."""
    sessions = pd.read_csv(DATA_DIR / 'ga_sessions.csv', dtype = {'client_id': str})
    hits = pd.read_csv(DATA_DIR / 'ga_hits.csv')

    target_events = [
        'sub_car_claim_click',
        'sub_car_claim_submit_click',
        'sub_open_dialog_click',
        'sub_custom_question_submit_click',
        'sub_call_number_click',
        'sub_callback_submit_click',
        'sub_submit_success',
        'sub_car_request_submit_click'
        ]

    hits['target'] = hits['event_action'].apply(lambda x: 1 if x in target_events else 0)

    hits_grouped = hits.groupby('session_id').agg({'target': 'max'}).reset_index()
    df = sessions.merge(hits_grouped, how = 'left', on = 'session_id')
    df = df.dropna(subset = ['target'])

    # Removal observations containing non-informative values
    uninformative_values = ['(not set)', '(none)', 'not set', 'none', 'null', 'unknown', '', '-', '--']
    columns_to_clean = ['device_screen_resolution', 'device_browser', 'geo_country', 'geo_city']
    
    for column in columns_to_clean:
        if column in df.columns:
            df[column] = df[column].astype(str).str.strip().str.lower()
            df = df[~df[column].isin(uninformative_values)]

    x = df.drop(columns = ['target'], axis = 1)
    y = df['target'].astype('int64')

    data_cleaning = Pipeline(steps = [
        ('processing_passes', FunctionTransformer(processing_passes)),
        ('processing_outliers', FunctionTransformer(processing_outliers)),
        ('create_features', FunctionTransformer(create_features)),
        ('drop_features', FunctionTransformer(drop_features))
    ])

    numerical_transformer = Pipeline(steps = [
        ('imputer', SimpleImputer(strategy = 'median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps = [
        ('imputer', SimpleImputer(strategy = 'most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown = 'ignore'))
    ])

    preprocessor = ColumnTransformer(transformers = [
        ('numerical', numerical_transformer, make_column_selector(dtype_include = ['int64', 'float64'])),
        ('categorical', categorical_transformer, make_column_selector(dtype_include = object))
    ])

    models = [
        RandomForestClassifier(n_estimators = 100, class_weight = 'balanced', random_state = 42),
        LogisticRegression(solver = 'liblinear', class_weight = 'balanced', random_state = 42),
        MLPClassifier(hidden_layer_sizes = (250,), activation = 'relu', alpha = 0.01, max_iter = 300, random_state = 42)
    ]
    
    best_score = 0.0
    best_pipeline = None

    for model in models:
        pipeline = Pipeline(steps = [
            ('data_cleaning', data_cleaning),
            ('preprocessing', preprocessor),
            ('classifier', model)
        ])
        scores = cross_val_score(pipeline, x, y, cv = 5, scoring = 'roc_auc')
        print(f'Model: {type(model).__name__} - ROC-AUC (mean) = {scores.mean():.4f}, ROC-AUC (std) = {scores.std():.4f}')

        if scores.mean() > best_score:
            best_score = scores.mean()
            best_pipeline = pipeline

    print(f'Best model: {type(best_pipeline.named_steps['classifier']).__name__} with ROC-AUC score = {best_score:.4f}')

    best_pipeline.fit(x, y)

    MODEL_DIR.mkdir(parents = True, exist_ok = True)
    file_path = MODEL_DIR / 'predict_action_pipeline.pkl'

    with open(file_path, 'wb') as file:
        dill.dump({
            'model': best_pipeline,
            'metadata': {
                'name': 'Pipeline for Binary Classification',
                'author': 'https://github.com/mltide',
                'version': 1,
                'date': datetime.now(),
                'type': type(best_pipeline.named_steps['classifier']).__name__,
                'roc_auc': best_score,
            }
        }, file, recurse = True)

if __name__ == '__main__':
    main()
