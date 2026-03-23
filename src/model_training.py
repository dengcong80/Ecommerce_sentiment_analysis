from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import numpy as np

# 1. 逻辑回归模型
lr = LogisticRegression(random_state=42, max_iter=1000, C=1.0, solver='liblinear')

# 2. 随机森林模型
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)

# 3. 交叉验证（5折）
cv_scores_lr = cross_val_score(lr, X_train_tfidf, y_train, cv=5, scoring='roc_auc')
cv_scores_rf = cross_val_score(rf, X_train_tfidf, y_train, cv=5, scoring='roc_auc')

print("=== 交叉验证 AUC ===")
print(f"Logistic Regression CV AUC: {np.mean(cv_scores_lr):.4f} ± {np.std(cv_scores_lr):.4f}")
print(f"Random Forest CV AUC: {np.mean(cv_scores_rf):.4f} ± {np.std(cv_scores_rf):.4f}")

# 4. 训练最终模型
lr.fit(X_train_tfidf, y_train)
rf.fit(X_train_tfidf, y_train)

# 5. 在测试集上预测
y_pred_proba_lr = lr.predict_proba(X_test_tfidf)[:, 1]
y_pred_proba_rf = rf.predict_proba(X_test_tfidf)[:, 1]

# 6. 计算测试集 AUC
auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
auc_rf = roc_auc_score(y_test, y_pred_proba_rf)

print(f"\n=== 测试集 AUC ===")
print(f"Logistic Regression Test AUC: {auc_lr:.4f}")
print(f"Random Forest Test AUC: {auc_rf:.4f}")

# 7. 输出分类报告（可选）
y_pred_lr = (y_pred_proba_lr > 0.5).astype(int)
y_pred_rf = (y_pred_proba_rf > 0.5).astype(int)

print("\n=== Logistic Regression Classification Report ===")
print(classification_report(y_test, y_pred_lr))

print("\n=== Random Forest Classification Report ===")
print(classification_report(y_test, y_pred_rf))

'''
当前模型可能达不到 0.96，以下是关键调优策略：
增加 N-Gram 范围：(1,4) 或 (1,5)
调整 TF-IDF 参数：
max_features=20000
min_df=3, max_df=0.9
使用更复杂的模型：
XGBoost / LightGBM
甚至微调 BERT（如 transformers 库）
特征工程增强：
添加评论长度、星级、有用性比例等数值特征
使用 ColumnTransformer 合并文本+数值特征
'''
from sklearn.model_selection import GridSearchCV
param_grid = {'C': [0.1, 1, 10], 'penalty': ['l1', 'l2']}
grid = GridSearchCV(LogisticRegression(solver='liblinear'), param_grid, cv=5, scoring='roc_auc')
grid.fit(x_train_tfidf, y_train)