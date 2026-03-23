# main.py
from src.data_loader import load_raw_data, create_recommended_label, save_cleaned_data
from src.text_cleaner import apply_cleaning
from src.eda import run_eda
from src.feature_engineering import fit_transform_tfidf, save_tfidf_vectorizer
from src.model_trainer import run_training_pipeline
from src.predictor import ReviewPredictor  # ← 只导入类，不是 predictor！
from sklearn.model_selection import train_test_split

def main():
    print("🚀 开始电商评论分析项目...")
    
    # Step 1: 加载 & 清洗数据
    df = load_raw_data()
    df = create_recommended_label(df)
    df = apply_cleaning(df)
    save_cleaned_data(df)
    
    # Step 2: EDA
    from src.data_loader import load_cleaned_data
    df_clean = load_cleaned_data()
    run_eda(df_clean)
    
    # Step 3: 特征工程
    X = df_clean['cleaned_text']
    y = df_clean['recommended']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    tfidf, X_train_tfidf, X_test_tfidf = fit_transform_tfidf(X_train, X_test)
    save_tfidf_vectorizer(tfidf)
    
    # Step 4: 训练模型
    results = run_training_pipeline(X_train_tfidf, y_train, X_test_tfidf, y_test)
    print(f"\n🎯 模型训练完成! RF Test AUC = {results['rf_auc_test']:.4f}")
    
    # Step 5: 训练完成后，再创建预测器并测试
    try:
        predictor = ReviewPredictor()  # ← 这里才实例化！
        sample_review = "This product is amazing! Fast delivery and great quality."
        result = predictor.predict(sample_review)
        print(f"\n🔍 示例预测结果:")
        print(f"   推荐概率：{result['rf_probability']:.2%}")
        print(f"   是否推荐：{'✅ 是' if result['recommended'] else '❌ 否'}")
    except Exception as e:
        print(f"\n⚠️ 预测示例跳过：{e}")

if __name__ == "__main__":
    main()