# src/predictor.py
import joblib
import os
from .text_cleaner import clean_text
from .feature_engineering import load_tfidf_vectorizer
from .config import MODELS_DIR, LR_MODEL_FILE, RF_MODEL_FILE

class ReviewPredictor:
    def __init__(self):
        self.tfidf = load_tfidf_vectorizer()
        self.lr = joblib.load(os.path.join(MODELS_DIR, LR_MODEL_FILE))
        self.rf = joblib.load(os.path.join(MODELS_DIR, RF_MODEL_FILE))

    def predict(self, review_text: str):
        """输入评论文本，输出预测结果"""
        cleaned = clean_text(review_text)
        vec = self.tfidf.transform([cleaned])
        
        prob_lr = self.lr.predict_proba(vec)[0][1]
        prob_rf = self.rf.predict_proba(vec)[0][1]
        
        # 决策：用 RF（通常更稳健）
        recommend = int(prob_rf > 0.5)
        
        return {
            'review_text': review_text,
            'cleaned_text': cleaned,
            'lr_probability': float(prob_lr),
            'rf_probability': float(prob_rf),
            'recommended': recommend
        }

'''# 全局实例（方便直接调用）
predictor = ReviewPredictor()'''