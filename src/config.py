# src/config.py
import os

# 路径配置
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

# 数据文件名
RAW_DATA_FILE = 'raw_reviews.csv'
CLEANED_DATA_FILE = 'cleaned_reviews.parquet'

# 模型文件名
TFIDF_MODEL_FILE = 'tfidf_vectorizer.pkl'
LR_MODEL_FILE = 'lr_model.pkl'
RF_MODEL_FILE = 'rf_model.pkl'

# 特征工程参数
TFIDF_PARAMS = {
    'ngram_range': (1, 3),
    'max_features': 10000,
    'min_df': 3,
    'max_df': 0.9,
    'stop_words': 'english',
    'lowercase': True,
    'token_pattern': r'\b[a-zA-Z]{2,}\b'
}

# 模型参数
LR_PARAMS = {
    'random_state': 42,
    'max_iter': 1000,
    'C': 1.0,
    'solver': 'liblinear'
}

RF_PARAMS = {
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1,
    'max_depth': 10,
    'min_samples_split': 10
}

# 评估参数
CV_FOLDS = 5