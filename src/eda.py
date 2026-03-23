# src/eda.py
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
import os
import platform

# ========== WordCloud 字体配置 ==========

def get_wordcloud_font_path():
    """获取 WordCloud 可用的 TrueType 字体路径"""
    system = platform.system()
    
    # Windows 字体路径
    if system == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/arial.ttf',           # Arial (最常用)
            'C:/Windows/Fonts/times.ttf',           # Times New Roman
            'C:/Windows/Fonts/verdana.ttf',         # Verdana
            'C:/Windows/Fonts/georgia.ttf',         # Georgia
            'C:/Windows/Fonts/calibri.ttf',         # Calibri
            'C:/Windows/Fonts/segoeui.ttf',         # Segoe UI
            'C:/Windows/Fonts/tahoma.ttf',          # Tahoma
        ]
    # macOS 字体路径
    elif system == 'Darwin':
        font_paths = [
            '/System/Library/Fonts/Helvetica.ttc',
            '/System/Library/Fonts/Arial.ttf',
            '/Library/Fonts/Arial.ttf',
        ]
    # Linux 字体路径
    else:
        font_paths = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
        ]
    
    # 返回第一个存在的路径
    for path in font_paths:
        if os.path.exists(path):
            print(f"✅ WordCloud 字体：{path}")
            return path
    
    # 如果都没有，返回 None（可能出错）
    print("⚠️ 未找到 TrueType 字体，尝试使用默认字体")
    return None

# 获取字体路径（全局）
WORDCLOUD_FONT_PATH = get_wordcloud_font_path()

# ========== 绘图函数 ==========

def plot_recommendation_distribution(df):
    """绘制推荐性分布图"""
    if df.empty or 'recommended' not in df.columns:
        print("⚠️ Data is empty, skipping distribution plot")
        return
    
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x='recommended', palette='Set2')
    plt.title('Recommendation Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Recommended (1=Yes, 0=No)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    
    # 添加数值标签
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', 
                   (p.get_x() + 0.3, p.get_height() + 5),
                   fontsize=10, ha='center')
    
    plt.tight_layout()
    plt.show()

def plot_helpfulness_vs_recommendation(df):
    """绘制有用性 vs 推荐性关系图"""
    if 'helpful_yes' not in df.columns or 'helpful_total' not in df.columns:
        print("⚠️ Missing helpfulness data, skipping this plot")
        return
    
    df_plot = df.copy()
    df_plot['helpfulness_ratio'] = df_plot['helpful_yes'] / (df_plot['helpful_total'] + 1e-8)
    
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df_plot, x='recommended', y='helpfulness_ratio', palette='Set2')
    plt.title('Helpfulness Ratio vs Recommendation', fontsize=14, fontweight='bold')
    plt.xlabel('Recommended (1=Yes, 0=No)', fontsize=12)
    plt.ylabel('Helpfulness Ratio', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def generate_wordcloud(texts, title="Word Cloud"):
    """生成词云"""
    if texts.empty:
        print("⚠️ No data, skipping word cloud")
        return
    
    text_all = ' '.join(texts.dropna().astype(str))
    if not text_all.strip():
        print("⚠️ Text is empty, skipping word cloud")
        return
    
    # 创建词云参数
    wc_params = {
        'width': 800,
        'height': 400,
        'background_color': 'white',
        'max_words': 200,
        'colormap': 'viridis',
        'min_font_size': 10,
    }
    
    # 如果有字体路径，添加字体配置
    if WORDCLOUD_FONT_PATH:
        wc_params['font_path'] = WORDCLOUD_FONT_PATH
    
    try:
        wc = WordCloud(**wc_params).generate(text_all)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.show()
        
    except ValueError as e:
        if "TrueType fonts" in str(e):
            print(f"⚠️ WordCloud 字体错误：{e}")
            print("💡 解决方案：")
            print("   1. 检查 Windows 字体文件夹：C:\\Windows\\Fonts\\")
            print("   2. 确认 arial.ttf 或其他字体文件存在")
            print("   3. 或安装 matplotlib 字体：pip install matplotlib")
        else:
            print(f"⚠️ WordCloud 错误：{e}")
    except Exception as e:
        print(f"⚠️ WordCloud 生成失败：{e}")

def run_eda(df):
    """执行全套 EDA 分析"""
    if df.empty:
        print("⚠️ Data is empty, skipping EDA analysis")
        return
    
    print("📊 Starting Exploratory Data Analysis...")
    print("-" * 60)
    
    # 1. 推荐性分布
    print("📈 Plot 1/4: Recommendation Distribution")
    plot_recommendation_distribution(df)
    
    # 2. 有用性 vs 推荐性
    if 'helpful_yes' in df.columns and 'helpful_total' in df.columns:
        print("📈 Plot 2/4: Helpfulness Ratio vs Recommendation")
        plot_helpfulness_vs_recommendation(df)
    else:
        print("⚠️ Skipping helpfulness plot (missing columns)")
    
    # 3. 词云分析
    print("☁️ Plot 3/4: All Reviews Word Cloud")
    generate_wordcloud(df['cleaned_text'], "All Reviews Word Cloud")
    
    if 'recommended' in df.columns:
        print("☁️ Plot 4/4: Recommended vs Not Recommended Word Clouds")
        generate_wordcloud(df[df['recommended']==1]['cleaned_text'], 
                          "Recommended Reviews Word Cloud")
        generate_wordcloud(df[df['recommended']==0]['cleaned_text'], 
                          "Not Recommended Reviews Word Cloud")
    
    print("-" * 60)
    print("✅ EDA Analysis Complete!")