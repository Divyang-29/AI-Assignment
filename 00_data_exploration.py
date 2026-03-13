"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - Task 0: Data Loading and Descriptive Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("DATASET LOADED")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    return df


# ─────────────────────────────────────────────
# 2. DESCRIPTIVE ANALYSIS
# ─────────────────────────────────────────────
def descriptive_analysis(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DESCRIPTIVE ANALYSIS")
    print("=" * 60)

    # --- Missing values ---
    print("\n[1] Missing values per column:")
    print(df.isnull().sum())

    # --- Class distribution ---
    print("\n[2] Class label distribution (class_label):")
    class_counts = df['class_label'].value_counts()
    print(class_counts)
    print(f"  Class balance ratio (True/False): "
          f"{class_counts.get(True, class_counts.get('TRUE', 0)) / len(df):.2%} real, "
          f"{class_counts.get(False, class_counts.get('FALSE', 0)) / len(df):.2%} fake")

    # --- Headline ground truth ---
    print("\n[3] News headline ground truth distribution:")
    print(df['news_headline_ground_truth'].value_counts())

    # --- Majority votes ---
    print("\n[4] Majority votes distribution:")
    print(df['majority_votes'].value_counts())

    # --- Unique headlines ---
    n_unique_headlines = df['news_headline'].nunique()
    print(f"\n[5] Unique news headlines: {n_unique_headlines}")
    print(f"    Total posts: {len(df)}")
    print(f"    Avg posts per headline: {len(df) / n_unique_headlines:.1f}")

    # --- Drop the 1 row with missing post ---
    df = df.dropna(subset=['post']).reset_index(drop=True)
    print(f"\n[INFO] Dropped rows with missing 'post'. Remaining: {len(df):,}")

    # --- Text length analysis ---
    df['post_length'] = df['post'].apply(lambda x: len(str(x).split()))
    df['post_char_length'] = df['post'].apply(lambda x: len(str(x)))
    df['headline_length'] = df['news_headline'].apply(lambda x: len(str(x).split()))

    print("\n[6] Post word-length statistics:")
    print(df['post_length'].describe())

    print("\n[7] Post length by class label:")
    print(df.groupby('class_label')['post_length'].describe())

    # ─────────────────────────────────────────────
    # 3. VISUALISATIONS
    # ─────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    fig.suptitle("CW1 – Descriptive Analysis of Social Media Dataset", fontsize=14, fontweight='bold')

    # (a) Class distribution
    ax1 = fig.add_subplot(gs[0, 0])
    colors = ['#2ecc71', '#e74c3c']
    class_counts.plot(kind='bar', ax=ax1, color=colors, edgecolor='black')
    ax1.set_title("Class Label Distribution")
    ax1.set_xlabel("Class Label")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis='x', rotation=0)
    for bar in ax1.patches:
        ax1.annotate(f'{int(bar.get_height()):,}',
                     (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)

    # (b) Majority vote distribution
    ax2 = fig.add_subplot(gs[0, 1])
    df['majority_votes'].value_counts().plot(kind='bar', ax=ax2, color='#3498db', edgecolor='black')
    ax2.set_title("Majority Vote Distribution")
    ax2.set_xlabel("Vote")
    ax2.set_ylabel("Count")
    ax2.tick_params(axis='x', rotation=15)

    # (c) Headline ground truth
    ax3 = fig.add_subplot(gs[0, 2])
    df['news_headline_ground_truth'].value_counts().plot(kind='bar', ax=ax3,
                                                         color='#9b59b6', edgecolor='black')
    ax3.set_title("Headline Ground Truth Distribution")
    ax3.set_xlabel("Ground Truth")
    ax3.set_ylabel("Count")
    ax3.tick_params(axis='x', rotation=0)

    # (d) Post length distribution
    ax4 = fig.add_subplot(gs[1, 0])
    df['post_length'].clip(upper=200).hist(bins=50, ax=ax4, color='#1abc9c', edgecolor='black')
    ax4.set_title("Post Length Distribution (words, clipped at 200)")
    ax4.set_xlabel("Word Count")
    ax4.set_ylabel("Frequency")

    # (e) Post length by class
    ax5 = fig.add_subplot(gs[1, 1])
    for label, color in zip(df['class_label'].unique(), ['#2ecc71', '#e74c3c']):
        subset = df[df['class_label'] == label]['post_length'].clip(upper=200)
        ax5.hist(subset, bins=40, alpha=0.6, label=str(label), color=color, edgecolor='black')
    ax5.set_title("Post Length by Class Label")
    ax5.set_xlabel("Word Count")
    ax5.set_ylabel("Frequency")
    ax5.legend()

    # (f) Posts per headline
    ax6 = fig.add_subplot(gs[1, 2])
    posts_per_headline = df.groupby('news_headline').size()
    posts_per_headline.clip(upper=300).hist(bins=40, ax=ax6, color='#e67e22', edgecolor='black')
    ax6.set_title("Posts per Headline Distribution")
    ax6.set_xlabel("Number of Posts")
    ax6.set_ylabel("Number of Headlines")

    plt.tight_layout()
    plt.savefig("descriptive_analysis.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n[INFO] Saved descriptive_analysis.png")

    # --- Cross-tabulation: headline ground truth x majority vote → class label ---
    print("\n[8] Cross-tab: Headline Ground Truth x Majority Vote → Class Label:")
    if 'news_headline_ground_truth' in df.columns and 'majority_votes' in df.columns:
        ct = pd.crosstab(
            [df['news_headline_ground_truth'], df['majority_votes']],
            df['class_label']
        )
        print(ct)

    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    DATA_PATH = "social-media-release.csv"
    df = load_data(DATA_PATH)
    df = descriptive_analysis(df)

    # Save processed dataset
    df.to_csv("social_media_processed_meta.csv", index=False)
    print("\n[INFO] Saved social_media_processed_meta.csv")


if __name__ == "__main__":
    main()