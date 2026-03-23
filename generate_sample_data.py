# generate_sample_data.py
import pandas as pd
import numpy as np
import os

# 确保 data 目录存在
os.makedirs('data', exist_ok=True)

# 设置随机种子保证可复现
np.random.seed(42)

# ========== 评论文本模板 ==========
positive_reviews = [
    "Absolutely love this product! Exceeded all my expectations.",
    "Great quality and fast shipping. Highly recommend!",
    "Best purchase I've made this year. Worth every penny!",
    "Excellent product! Works perfectly as described.",
    "Amazing value for money. Very satisfied with my purchase.",
    "Outstanding quality! Will definitely buy again.",
    "Perfect! Exactly what I was looking for.",
    "Superb product with excellent customer service.",
    "Very happy with this purchase. Great features!",
    "Fantastic product! Exceeded my expectations completely.",
    "Love it! Great design and functionality.",
    "Highly recommend this to everyone. Top quality!",
    "Excellent build quality and very durable.",
    "Great product at a reasonable price.",
    "Very pleased with this purchase. Works great!",
    "Amazing product! Fast delivery and well packaged.",
    "Perfect fit and excellent quality. Very satisfied!",
    "Great value! Works better than expected.",
    "Wonderful product! Would definitely recommend.",
    "Excellent! No complaints at all. Very happy!",
]

negative_reviews = [
    "Terrible quality. Broke after one day of use.",
    "Very disappointed. Not worth the money at all.",
    "Poor quality product. Would not recommend.",
    "Complete waste of money. Do not buy!",
    "Horrible experience. Product stopped working immediately.",
    "Very poor quality. Fell apart within a week.",
    "Not as described. Very misleading product page.",
    "Terrible customer service and poor product quality.",
    "Worst purchase ever. Total disappointment.",
    "Cheap materials. Broke very easily.",
    "Very unsatisfied. Product does not work as advertised.",
    "Poor build quality. Would not buy again.",
    "Disappointed with this purchase. Not recommended.",
    "Terrible product. Returned immediately.",
    "Very bad quality. Money wasted.",
    "Not worth it at all. Very poor quality.",
    "Horrible product. Do not recommend to anyone.",
    "Cheap and flimsy. Broke on first use.",
    "Very unhappy with this purchase. Poor quality.",
    "Terrible! Would give zero stars if I could.",
]

neutral_reviews = [
    "Product is okay. Nothing special but works.",
    "Average quality. Gets the job done.",
    "It's fine. Not great, not terrible.",
    "Decent product for the price.",
    "Works as expected. No complaints.",
    "Average product. Could be better.",
    "It's okay. Meets basic requirements.",
    "Fair quality. Nothing to write home about.",
    "Moderate quality. Acceptable for the price.",
    "Standard product. Does what it should.",
]

# ========== 生成数据 ==========
n_samples = 1000  # 生成 1000 条数据

data = []
for i in range(n_samples):
    review_id = f"R{i+1:06d}"  # R000001, R000002, ...
    
    # 根据评分分布选择评论类型（模拟真实分布：更多正面评价）
    rating_type = np.random.choice(['positive', 'negative', 'neutral'], p=[0.6, 0.25, 0.15])
    
    if rating_type == 'positive':
        review_text = np.random.choice(positive_reviews)
        rating = np.random.choice([4, 5], p=[0.3, 0.7])  # 正面评价多为 4-5 星
        helpful_yes = np.random.randint(5, 30)
        helpful_total = np.random.randint(helpful_yes, 40)
    elif rating_type == 'negative':
        review_text = np.random.choice(negative_reviews)
        rating = np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])  # 负面评价多为 1-2 星
        helpful_yes = np.random.randint(0, 15)
        helpful_total = np.random.randint(helpful_yes, 25)
    else:
        review_text = np.random.choice(neutral_reviews)
        rating = 3  # 中性评价为 3 星
        helpful_yes = np.random.randint(2, 10)
        helpful_total = np.random.randint(helpful_yes, 20)
    
    # 添加一些变化使评论更真实
    review_text = review_text + f" (Review #{i+1})"
    
    # recommended 字段：rating >= 4 为 1，否则为 0
    recommended = 1 if rating >= 4 else 0
    
    data.append({
        'review_id': review_id,
        'review_text': review_text,
        'rating': rating,
        'helpful_yes': helpful_yes,
        'helpful_total': helpful_total,
        'recommended': recommended
    })

# 创建 DataFrame
df = pd.DataFrame(data)

# 保存为 CSV
output_path = 'data/raw_reviews.csv'
df.to_csv(output_path, index=False, encoding='utf-8-sig')

# ========== 打印统计信息 ==========
print("=" * 60)
print("✅ 测试数据生成完成！")
print("=" * 60)
print(f"📁 文件路径：{output_path}")
print(f"📊 总记录数：{len(df)}")
print()
print("📈 数据分布统计：")
print("-" * 60)
print(f"评分分布:\n{df['rating'].value_counts().sort_index()}")
print()
print(f"推荐性分布:\n{df['recommended'].value_counts()}")
print()
print(f"有用性比例统计:")
df['helpfulness_ratio'] = df['helpful_yes'] / (df['helpful_total'] + 1e-8)
print(f"  最小值：{df['helpfulness_ratio'].min():.2f}")
print(f"  最大值：{df['helpfulness_ratio'].max():.2f}")
print(f"  平均值：{df['helpfulness_ratio'].mean():.2f}")
print()
print("📋 前 5 条数据预览：")
print("-" * 60)
print(df.head().to_string())
print()
print("📋 后 5 条数据预览：")
print("-" * 60)
print(df.tail().to_string())
print("=" * 60)