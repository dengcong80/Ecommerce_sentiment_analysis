# src/feature_engineering.py
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import TFIDF_PARAMS
import joblib
import os
from .config import MODELS_DIR, TFIDF_MODEL_FILE

def build_tfidf_vectorizer():
    """构建并返回 TF-IDF 向量化器"""
    return TfidfVectorizer(**TFIDF_PARAMS)

def fit_transform_tfidf(X_train, X_test):
    """拟合训练集 + 转换训练/测试集"""
    tfidf = build_tfidf_vectorizer()
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    return tfidf, X_train_tfidf, X_test_tfidf

def save_tfidf_vectorizer(tfidf):
    """保存向量化器"""
    path = os.path.join(MODELS_DIR, TFIDF_MODEL_FILE)
    joblib.dump(tfidf, path)
    print(f"✅ TF-IDF 向量化器已保存: {path}")

def load_tfidf_vectorizer():
    """加载向量化器"""
    path = os.path.join(MODELS_DIR, TFIDF_MODEL_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"向量化器未训练！请先运行特征工程。")
    return joblib.load(path)