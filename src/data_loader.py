# src/data_loader.py
import pandas as pd
import os
from .config import DATA_DIR, RAW_DATA_FILE, CLEANED_DATA_FILE

def load_raw_data():
    """加载原始数据"""
    path = os.path.join(DATA_DIR, RAW_DATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"原始数据未找到: {path}")
    df = pd.read_csv(path)
    print(f"✅ 加载原始数据: {len(df)} 条")
    return df

def create_recommended_label(df):
    """根据 rating 创建 recommended 标签"""
    if 'rating' in df.columns:
        df['recommended'] = (df['rating'] >= 4).astype(int)
    elif 'overall' in df.columns:
        df['recommended'] = (df['overall'] >= 4).astype(int)
    else:
        raise ValueError("数据中缺少 rating 或 overall 字段！")
    return df

def save_cleaned_data(df):
    """保存清洗后数据（parquet 格式更快）"""
    path = os.path.join(DATA_DIR, CLEANED_DATA_FILE)
    df.to_parquet(path, index=False)
    print(f"💾 清洗后数据已保存至: {path}")

def load_cleaned_data():
    """加载清洗后数据"""
    path = os.path.join(DATA_DIR, CLEANED_DATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"清洗后数据未找到: {path}")
    df = pd.read_parquet(path)
    print(f"✅ 加载清洗后数据: {len(df)} 条")
    return df