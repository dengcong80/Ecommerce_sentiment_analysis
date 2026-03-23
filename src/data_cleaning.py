'''
数据来源建议：
公开数据集：
Amazon Product Reviews (https://nijianmo.github.io/amazon/index.html)
Yelp Dataset (https://www.yelp.com/dataset)
JD.com / Taobao 爬虫数据（需合规授权）
Kaggle 上的电商评论数据集
'''
import pandas as pd
import re
import jieba  # 如果是中文数据
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 加载数据
df = pd.read_csv('reviews.csv')  # 假设文件名
print(f"原始数据量: {len(df)}")

# 1. 去除缺失值
df = df.dropna(subset=['review_text', 'recommended'])

# 2. 清洗评论文本（英文示例）
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()  # 转小写
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # 去除非字母字符
    text = re.sub(r'\s+', ' ', text).strip()  # 去除多余空格
    return text

df['cleaned_text'] = df['review_text'].apply(clean_text)

# 3. 去除极短评论（如少于5个词）
df = df[df['cleaned_text'].str.split().str.len() >= 5]

# 4. 创建标签：推荐性（根据评分或直接提供）
# 如果没有 recommended 列，可基于 rating 创建
if 'recommended' not in df.columns:
    df['recommended'] = (df['rating'] >= 4).astype(int)

# 5. 可选：去除停用词（英文）
stop_words = set(stopwords.words('english'))
df['cleaned_text'] = df['cleaned_text'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in stop_words])
)

print(f"清洗后数据量: {len(df)}")