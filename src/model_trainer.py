# src/model_trainer.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, classification_report
import joblib
import os
import numpy as np
from .config import (
    LR_PARAMS, RF_PARAMS, CV_FOLDS,
    MODELS_DIR, LR_MODEL_FILE, RF_MODEL_FILE
)

def train_logistic_regression(X_train, y_train):
    """训练逻辑回归模型"""
    lr = LogisticRegression(**LR_PARAMS)
    cv_scores = cross_val_score(lr, X_train, y_train, cv=CV_FOLDS, scoring='roc_auc')
    print(f"[LR] CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std()*2:.4f}")
    lr.fit(X_train, y_train)
    return lr, cv_scores

def train_random_forest(X_train, y_train):
    """训练随机森林模型"""
    rf = RandomForestClassifier(**RF_PARAMS)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=CV_FOLDS, scoring='roc_auc')
    print(f"[RF] CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std()*2:.4f}")
    rf.fit(X_train, y_train)
    return rf, cv_scores

def evaluate_model(model, X_test, y_test, name="Model"):
    """评估模型性能"""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"{name} Test AUC: {auc:.4f}")
    return auc, y_pred_proba

def save_model(model, filename):
    """保存模型到磁盘"""
    path = os.path.join(MODELS_DIR, filename)
    os.makedirs(MODELS_DIR, exist_ok=True)  # 确保目录存在
    joblib.dump(model, path)
    print(f"✅ Model saved: {path}")

def run_training_pipeline(X_train_tfidf, y_train, X_test_tfidf, y_test):
    """
    完整训练流程
    
    参数:
        X_train_tfidf: 训练集特征
        y_train: 训练集标签
        X_test_tfidf: 测试集特征
        y_test: 测试集标签
    
    返回:
        dict: 包含各模型 AUC 分数的字典
    """
    print("-" * 60)
    print(f"训练集样本数：{X_train_tfidf.shape[0]}")
    print(f"测试集样本数：{X_test_tfidf.shape[0]}")
    print(f"特征维度：{X_train_tfidf.shape[1]}")
    print("-" * 60)
    
    # 训练模型
    print("\n🔧 Training Logistic Regression...")
    lr, lr_cv = train_logistic_regression(X_train_tfidf, y_train)
    
    print("\n🔧 Training Random Forest...")
    rf, rf_cv = train_random_forest(X_train_tfidf, y_train)
    
    # 评估模型
    print("\n📊 Evaluating Models on Test Set...")
    auc_lr, _ = evaluate_model(lr, X_test_tfidf, y_test, "Logistic Regression")
    auc_rf, _ = evaluate_model(rf, X_test_tfidf, y_test, "Random Forest")
    
    # 保存模型
    print("\n💾 Saving Models...")
    save_model(lr, LR_MODEL_FILE)
    save_model(rf, RF_MODEL_FILE)
    
    # 输出分类报告（可选）
    print("\n📋 Random Forest Classification Report:")
    y_pred_rf = rf.predict(X_test_tfidf)
    print(classification_report(y_test, y_pred_rf, target_names=['Not Recommended', 'Recommended']))
    
    return {
        'lr_auc_test': auc_lr,
        'rf_auc_test': auc_rf,
        'lr_cv_mean': lr_cv.mean(),
        'rf_cv_mean': rf_cv.mean(),
        'lr_cv_std': lr_cv.std(),
        'rf_cv_std': rf_cv.std()
    }