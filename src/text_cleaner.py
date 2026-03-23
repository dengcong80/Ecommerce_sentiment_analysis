# src/text_cleaner.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# 下载停用词（首次运行需执行）
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt')
    stop_words = set(stopwords.words('english'))

def clean_text(text):
    """通用文本清洗函数"""
    if not isinstance(text, str):
        return ""
    # 转小写 + 去除非字母字符 + 去多余空格
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 分词 + 去停用词 + 过滤短词
    tokens = word_tokenize(text)
    tokens = [w for w in tokens 
              if w not in stop_words 
              and len(w) >= 2 
              and w not in string.punctuation]
    return ' '.join(tokens)

def apply_cleaning(df, text_col='review_text'):
    """对 DataFrame 的文本列批量清洗"""
    df = df.copy()
    df['cleaned_text'] = df[text_col].apply(clean_text)
    # 过滤极短文本
    df = df[df['cleaned_text'].str.split().str.len() >= 5].reset_index(drop=True)
    return df