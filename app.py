# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import os
import platform

# ========== 配置 ==========
st.set_page_config(page_title="E-commerce Review Analysis", layout="wide")
st.title("🛒 E-commerce Review Sentiment Analysis")

# ========== NLTK 停用词 ==========
try:
    stop_words = set(stopwords.words('english'))
except:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

# ========== 文本清洗 ==========
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split() if w not in stop_words and len(w) >= 2]
    return ' '.join(tokens)

# ========== WordCloud 字体检测 ==========
def get_font_path():
    """检测可用的 TrueType 字体（带 PIL 验证）"""
    system = platform.system()
    
    if system == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/arial.ttf',
            'C:/Windows/Fonts/arialbd.ttf',
            'C:/Windows/Fonts/calibri.ttf',
            'C:/Windows/Fonts/verdana.ttf',
            'C:/Windows/Fonts/times.ttf',
            'C:/Windows/Fonts/georgia.ttf',
            'C:/Windows/Fonts/tahoma.ttf',
            'C:/Windows/Fonts/segoeui.ttf',
            'C:/Windows/Fonts/msyh.ttc',      # 微软雅黑
            'C:/Windows/Fonts/simhei.ttf',    # 黑体
            'C:/Windows/Fonts/simsun.ttc',    # 宋体
        ]
    elif system == 'Darwin':
        font_paths = [
            '/System/Library/Fonts/Helvetica.ttc',
            '/Library/Fonts/Arial.ttf',
        ]
    else:
        font_paths = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        ]
    
    # 检查每个路径：不仅存在，还要能被 PIL 加载
    for path in font_paths:
        if os.path.exists(path):
            try:
                from PIL import ImageFont
                # ✅ 关键：尝试加载字体验证
                font = ImageFont.truetype(path, size=12)
                print(f"✅ Font verified: {path}")
                return path
            except Exception as e:
                print(f"⚠️ Font load failed {path}: {e}")
                continue
    
    # 备选：从 matplotlib 获取字体
    try:
        import matplotlib.font_manager as fm
        font_files = fm.findSystemFonts(fontext='ttf')
        for font_file in font_files[:10]:
            try:
                from PIL import ImageFont
                font = ImageFont.truetype(font_file, size=12)
                print(f"✅ Matplotlib font: {font_file}")
                return font_file
            except:
                continue
    except Exception as e:
        print(f"⚠️ Matplotlib font search failed: {e}")
    
    print("❌ No valid TrueType font found")
    return None

FONT_PATH = get_font_path()

# ========== 生成示例数据 ==========
def generate_sample_data(n=500):
    """生成示例数据"""
    np.random.seed(42)
    
    reviews = [
        "Great product! Works perfectly.",
        "Terrible quality, broke after one day.",
        "Amazing value for money.",
        "Not worth the price.",
        "Excellent battery life!",
        "Screen is too dim.",
        "Best purchase ever!",
        "Complete waste of money.",
        "Good product but shipping was slow.",
        "Perfect! Exactly what I needed."
    ]
    
    data = []
    for i in range(n):
        data.append({
            'review_text': reviews[i % len(reviews)] + f" (Review #{i+1})",
            'rating': int(np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.1, 0.3, 0.4])),
            'helpful_yes': int(np.random.randint(0, 20)),
            'helpful_total': int(np.random.randint(1, 25))
        })
    
    return pd.DataFrame(data)

# ========== 词云函数（带错误处理） ==========
# ========== 词云函数（带调试输出） ==========
def plot_wordcloud(texts, title):
    """生成词云，带详细错误处理"""
    if texts.empty:
        st.warning("No data for word cloud")
        return
    
    text_all = ' '.join(texts.dropna().astype(str))
    if not text_all.strip():
        st.warning("Text is empty")
        return
    
    # 检查字体
    if FONT_PATH is None:
        st.warning(f"⚠️ WordCloud skipped: No TrueType font found")
        st.info("💡 To fix: Run diagnostic commands in PowerShell")
        return
    
    # 创建词云
    params = {
        'width': 600,
        'height': 300,
        'background_color': 'white',
        'max_words': 200,
        'colormap': 'viridis',
        'font_path': FONT_PATH,
    }
    
    try:
        wc = WordCloud(**params).generate(text_all)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=14)
        st.pyplot(fig)
        plt.close(fig)
    except Exception as e:
        st.error(f"WordCloud error: {str(e)}")
        # 🔍 添加调试信息
        st.code(f"""
Debug Info:
- FONT_PATH: {FONT_PATH}
- File exists: {os.path.exists(FONT_PATH) if FONT_PATH else 'N/A'}
- File size: {os.path.getsize(FONT_PATH) if FONT_PATH and os.path.exists(FONT_PATH) else 'N/A'}
        """)
        st.info("💡 Try running: streamlit cache clear && streamlit run app.py")
# ========== 主程序 ==========

# 侧边栏
st.sidebar.header("📥 Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload CSV (review_text, rating)", type=["csv"])

# 显示字体信息
st.sidebar.info(f"🔤 Font: {FONT_PATH if FONT_PATH else 'Not Found'}")

# 加载数据
if uploaded_file is None:
    st.info("💡 No file uploaded. Using 500 sample reviews.")
    df = generate_sample_data(500)
    st.success(f"✅ Generated {len(df)} reviews")
else:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df)} reviews")
    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.stop()

# 数据预处理
with st.spinner("🧹 Cleaning..."):
    if 'recommended' not in df.columns:
        df['recommended'] = (df.get('rating', df.get('overall', 0)) >= 4).astype(int)
    df['cleaned_text'] = df['review_text'].apply(clean_text)
    df = df[df['cleaned_text'].str.split().str.len() >= 5].reset_index(drop=True)

st.sidebar.metric("After Cleaning", len(df))

# 训练模型
with st.spinner("🤖 Training..."):
    X = df['cleaned_text']
    y = df['recommended']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    tfidf = TfidfVectorizer(ngram_range=(1, 3), max_features=10000, min_df=3, max_df=0.9, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf.fit(X_train_tfidf, y_train)
    
    y_pred_proba = rf.predict_proba(X_test_tfidf)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)

# 展示结果
col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews", len(df))
col2.metric("Recommended", df['recommended'].sum())
col3.metric("Model AUC", f"{auc:.3f}")

# 分布图
st.subheader("📊 Recommendation Distribution")
fig1, ax1 = plt.subplots(figsize=(6, 4))
df['recommended'].value_counts().plot(kind='bar', ax=ax1, color=['#ff9999', '#66b3ff'])
ax1.set_xticklabels(['Not Recommended', 'Recommended'], rotation=0)
ax1.set_ylabel('Count')
for p in ax1.patches:
    ax1.annotate(f'{int(p.get_height())}', (p.get_x() + 0.3, p.get_height() + 5))
st.pyplot(fig1)
plt.close(fig1)

# 模型性能
st.subheader(f"🎯 Model Performance (AUC = {auc:.3f})")
if auc > 0.9:
    st.success("🟢 Excellent!")
elif auc > 0.8:
    st.warning("🟡 Good")
else:
    st.error("🔴 Needs Optimization")
st.progress(min(auc, 1.0))

# 词云
st.subheader("☁️ Word Cloud")
if FONT_PATH:
    st.success(f"✅ Font found: {FONT_PATH}")
    tab1, tab2, tab3 = st.tabs(["All Reviews", "Recommended", "Not Recommended"])
    with tab1:
        plot_wordcloud(df['cleaned_text'], "All Reviews")
    with tab2:
        plot_wordcloud(df[df['recommended']==1]['cleaned_text'], "Recommended")
    with tab3:
        plot_wordcloud(df[df['recommended']==0]['cleaned_text'], "Not Recommended")
else:
    st.warning("⚠️ WordCloud disabled: No TrueType font found on this system")
    st.info("💡 Charts and predictions still work! Only word clouds are affected.")

# 预测
st.subheader("🔍 Predict New Review")
user_input = st.text_area("Enter review:", "This product is amazing! Great quality and fast shipping.")
if st.button("Predict"):
    if user_input.strip():
        cleaned = clean_text(user_input)
        vec = tfidf.transform([cleaned])
        prob = rf.predict_proba(vec)[0][1]
        col1, col2 = st.columns(2)
        col1.metric("Probability", f"{prob:.2%}")
        if prob > 0.5:
            col2.success("✅ RECOMMENDED")
        else:
            col2.error("❌ NOT RECOMMENDED")
    else:
        st.warning("Please enter a review!")

# 有用性
if 'helpful_yes' in df.columns and 'helpful_total' in df.columns:
    st.subheader("💡 Helpfulness vs Recommendation")
    df_plot = df.copy()
    df_plot['helpfulness_ratio'] = df_plot['helpful_yes'] / (df_plot['helpful_total'] + 1e-8)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df_plot, x='recommended', y='helpfulness_ratio', ax=ax2)
    ax2.set_xticklabels(['Not Recommended', 'Recommended'])
    ax2.set_ylabel('Helpfulness Ratio')
    st.pyplot(fig2)
    plt.close(fig2)

# 页脚
st.markdown("---")
st.caption("Built with Streamlit | E-commerce Review Sentiment Analysis")