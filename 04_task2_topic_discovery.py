"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - Task 2: Topic Discovery with NLU

Two text representation strategies:
  1. LDA  (Latent Dirichlet Allocation) - probabilistic generative model
  2. TF-IDF + K-Means clustering        - vector-space approach

Analysis includes:
  - Topic word distributions
  - Topic prevalence by class label (real vs fake)
  - Topic prevalence by headline ground truth
  - Coherence scores (LDA)
  - Dominant topic assignment per document
""" 

import os, json, pickle, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# NLP
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
import gensim
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel

sys.path.insert(0, os.path.dirname(__file__))
from nlp_preprocessing import preprocess_series, build_combined_text

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEED         = 42
N_TOPICS     = 10       # baseline, will be tuned
MAX_ITER_LDA = 20
LDA_SAVE     = "best_lda_model.pkl"
KMEANS_SAVE  = "best_kmeans_model.pkl"
TFIDF_SAVE   = "topic_tfidf_vectorizer.pkl"

np.random.seed(SEED)


# ─────────────────────────────────────────────
# 1.  PREPROCESSING
# ─────────────────────────────────────────────
def prepare_corpus(df):
    """Return cleaned token lists and joined strings for vectorisers."""
    # Use post + headline combined for richer topic signal
    raw = build_combined_text(df, strategy='combined')
    print("[Task2] Preprocessing corpus ...")
    token_lists = preprocess_series(raw, remove_stopwords=True, pos_filter=True, join=False)
    # Remove very short documents
    token_lists = token_lists.apply(lambda t: t if len(t) >= 3 else [])
    joined = token_lists.apply(lambda t: ' '.join(t))
    print(f"[Task2] Preprocessed {len(token_lists):,} documents.")
    return token_lists, joined


# ─────────────────────────────────────────────
# 2.  LDA TOPIC MODELLING
# ─────────────────────────────────────────────
def train_lda(token_lists, n_topics=N_TOPICS, passes=10):
    """
    Train Gensim LDA model.
    Returns: lda_model, dictionary, corpus, topic assignments per document.
    """
    print(f"\n[LDA] Training with n_topics={n_topics}, passes={passes} ...")
    dictionary = corpora.Dictionary(token_lists)
    # Filter extremes: remove tokens in <5 docs or >50% of docs
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=20_000)
    corpus = [dictionary.doc2bow(tokens) for tokens in token_lists]

    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=n_topics,
        random_state=SEED,
        passes=passes,
        alpha='auto',
        eta='auto',
        chunksize=2000,
        minimum_probability=0.0
    )

    # Compute coherence (C_V score - higher is better)
    coherence_model = CoherenceModel(
        model=lda, texts=token_lists,
        dictionary=dictionary, coherence='c_v'
    )
    c_v = coherence_model.get_coherence()
    print(f"[LDA] Coherence (C_V) = {c_v:.4f}")

    return lda, dictionary, corpus, c_v


def get_doc_topics(lda, corpus, n_topics):
    """Return dominant topic index and probability for each document."""
    doc_topics = []
    for bow in corpus:
        topic_probs = lda.get_document_topics(bow, minimum_probability=0.0)
        topic_probs_sorted = sorted(topic_probs, key=lambda x: -x[1])
        dominant = topic_probs_sorted[0][0]
        prob     = topic_probs_sorted[0][1]
        doc_topics.append((dominant, prob))
    return doc_topics


def tune_lda_n_topics(token_lists, topic_range=range(5, 21, 5)):
    """
    Try multiple values of n_topics and select best by coherence score.
    """
    print("\n[LDA] Tuning number of topics ...")
    dictionary = corpora.Dictionary(token_lists)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=20_000)
    corpus = [dictionary.doc2bow(tokens) for tokens in token_lists]

    scores = {}
    for k in topic_range:
        lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=k,
                       random_state=SEED, passes=5, chunksize=2000)
        cm = CoherenceModel(model=lda, texts=token_lists,
                            dictionary=dictionary, coherence='c_v')
        cv = cm.get_coherence()
        scores[k] = cv
        print(f"  n_topics={k:3d}  C_V={cv:.4f}")

    best_k = max(scores, key=scores.get)
    print(f"  -> Best n_topics: {best_k}")

    plt.figure(figsize=(8, 4))
    plt.plot(list(scores.keys()), list(scores.values()), 'bo-')
    plt.axvline(best_k, color='red', linestyle='--', label=f'Best k={best_k}')
    plt.xlabel("Number of Topics"); plt.ylabel("Coherence Score (C_V)")
    plt.title("LDA Topic Coherence vs Number of Topics")
    plt.legend(); plt.tight_layout()
    plt.savefig("lda_coherence_scores.png", dpi=150, bbox_inches='tight')
    plt.show(); print("[INFO] Saved lda_coherence_scores.png")

    return best_k, scores


def print_lda_topics(lda, n_words=10):
    print("\n[LDA] Top words per topic:")
    for i in range(lda.num_topics):
        words = [w for w, _ in lda.show_topic(i, topn=n_words)]
        print(f"  Topic {i:2d}: {', '.join(words)}")


def plot_lda_topic_distribution(df, doc_topics):
    """Visualise topic distribution split by class label and headline truth."""
    df = df.copy()
    df['dominant_topic']     = [t for t, _ in doc_topics]
    df['topic_prob']         = [p for _, p in doc_topics]
    df['class_label_str']    = df['class_label'].astype(str).str.upper()
    df['headline_truth_str'] = df['news_headline_ground_truth'].astype(str).str.upper()

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("LDA: Topic Distribution by Label", fontsize=13, fontweight='bold')

    # By class label
    ct1 = df.groupby(['dominant_topic', 'class_label_str']).size().unstack(fill_value=0)
    ct1_norm = ct1.div(ct1.sum(axis=1), axis=0)
    ct1_norm.plot(kind='bar', ax=axes[0], color=['#e74c3c', '#2ecc71'], edgecolor='black')
    axes[0].set_title("Topic vs Class Label (Normalised)")
    axes[0].set_xlabel("Topic"); axes[0].set_ylabel("Proportion")
    axes[0].tick_params(axis='x', rotation=0); axes[0].legend(title='Class')

    # By headline ground truth
    ct2 = df.groupby(['dominant_topic', 'headline_truth_str']).size().unstack(fill_value=0)
    ct2_norm = ct2.div(ct2.sum(axis=1), axis=0)
    ct2_norm.plot(kind='bar', ax=axes[1], color=['#e74c3c', '#2ecc71'], edgecolor='black')
    axes[1].set_title("Topic vs Headline Ground Truth (Normalised)")
    axes[1].set_xlabel("Topic"); axes[1].set_ylabel("Proportion")
    axes[1].tick_params(axis='x', rotation=0); axes[1].legend(title='GT')

    plt.tight_layout()
    plt.savefig("lda_topic_by_label.png", dpi=150, bbox_inches='tight')
    plt.show(); print("[INFO] Saved lda_topic_by_label.png")
    return df


# ─────────────────────────────────────────────
# 3.  TF-IDF + K-MEANS CLUSTERING
# ─────────────────────────────────────────────
def train_kmeans(joined_texts, n_clusters=N_TOPICS):
    """
    Vectorise with TF-IDF then cluster with Mini-Batch K-Means.
    Returns: vectorizer, kmeans model, cluster assignments.
    """
    print(f"\n[KMeans] Training TF-IDF + KMeans (n_clusters={n_clusters}) ...")
    vectorizer = TfidfVectorizer(
        max_features=15_000, ngram_range=(1, 2),
        min_df=5, max_df=0.85, sublinear_tf=True
    )
    X = vectorizer.fit_transform(joined_texts)
    X_norm = normalize(X)

    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=SEED,
                         batch_size=2048, n_init=10, max_iter=300)
    km.fit(X_norm)
    labels = km.labels_
    print(f"[KMeans] Inertia: {km.inertia_:.2f}")

    # Silhouette on a sample (expensive on full corpus)
    sample_idx = np.random.choice(len(labels), min(5000, len(labels)), replace=False)
    sil = silhouette_score(X_norm[sample_idx], labels[sample_idx], metric='cosine')
    print(f"[KMeans] Silhouette (sample): {sil:.4f}")

    return vectorizer, km, labels, sil


def tune_kmeans_k(joined_texts, k_range=range(5, 21, 5)):
    """Elbow method + silhouette to choose optimal k."""
    print("\n[KMeans] Tuning k ...")
    vectorizer = TfidfVectorizer(max_features=10_000, min_df=5,
                                 max_df=0.85, sublinear_tf=True)
    X = normalize(vectorizer.fit_transform(joined_texts))
    sample_idx = np.random.choice(X.shape[0], min(5000, X.shape[0]), replace=False)

    inertias = {}; sils = {}
    for k in k_range:
        km = MiniBatchKMeans(n_clusters=k, random_state=SEED,
                             batch_size=2048, n_init=5, max_iter=200)
        km.fit(X)
        inertias[k] = km.inertia_
        sils[k]     = silhouette_score(X[sample_idx], km.labels_[sample_idx], metric='cosine')
        print(f"  k={k:3d}  Inertia={km.inertia_:.1f}  Silhouette={sils[k]:.4f}")

    best_k = max(sils, key=sils.get)
    print(f"  -> Best k (silhouette): {best_k}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(inertias.keys()), list(inertias.values()), 'bo-')
    axes[0].set_title("K-Means Elbow Curve"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
    axes[1].plot(list(sils.keys()), list(sils.values()), 'rs-')
    axes[1].axvline(best_k, color='green', linestyle='--', label=f'Best k={best_k}')
    axes[1].set_title("K-Means Silhouette Score"); axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("kmeans_tuning.png", dpi=150, bbox_inches='tight')
    plt.show(); print("[INFO] Saved kmeans_tuning.png")
    return best_k


def get_cluster_keywords(vectorizer, km, n_words=10):
    """Return top TF-IDF terms for each K-Means cluster centre."""
    terms    = vectorizer.get_feature_names_out()
    keywords = {}
    for i, centre in enumerate(km.cluster_centers_):
        top_idx = centre.argsort()[::-1][:n_words]
        keywords[i] = [terms[j] for j in top_idx]
    return keywords


def plot_kmeans_topics(df, labels, vectorizer, km):
    df = df.copy()
    df['km_cluster'] = labels
    df['class_label_str'] = df['class_label'].astype(str).str.upper()

    kw = get_cluster_keywords(vectorizer, km, n_words=8)
    print("\n[KMeans] Cluster top keywords:")
    for c, words in kw.items():
        print(f"  Cluster {c:2d}: {', '.join(words)}")

    # Cluster size
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("K-Means: Cluster Analysis", fontsize=13, fontweight='bold')

    ct = df.groupby(['km_cluster', 'class_label_str']).size().unstack(fill_value=0)
    ct_norm = ct.div(ct.sum(axis=1), axis=0)
    ct_norm.plot(kind='bar', ax=axes[0], color=['#e74c3c', '#2ecc71'], edgecolor='black')
    axes[0].set_title("Cluster vs Class Label (Normalised)")
    axes[0].set_xlabel("Cluster"); axes[0].set_ylabel("Proportion")
    axes[0].tick_params(axis='x', rotation=0); axes[0].legend(title='Class')

    # Heatmap of cluster keyword weights
    n_show = min(8, km.n_clusters)
    terms  = vectorizer.get_feature_names_out()
    centre_matrix = km.cluster_centers_[:n_show]
    top_term_idx  = np.argsort(centre_matrix.sum(axis=0))[::-1][:20]
    hm_data = pd.DataFrame(
        centre_matrix[:, top_term_idx],
        columns=[terms[i] for i in top_term_idx],
        index=[f"C{i}" for i in range(n_show)]
    )
    sns.heatmap(hm_data, ax=axes[1], cmap='YlOrRd', linewidths=0.3)
    axes[1].set_title("Top Term Weights per Cluster")
    axes[1].set_xlabel("Terms"); axes[1].set_ylabel("Cluster")

    plt.tight_layout()
    plt.savefig("kmeans_cluster_analysis.png", dpi=150, bbox_inches='tight')
    plt.show(); print("[INFO] Saved kmeans_cluster_analysis.png")


# ─────────────────────────────────────────────
# 4.  COMPARISON: LDA vs KMEANS
# ─────────────────────────────────────────────
def compare_methods(df, lda_topics, km_labels):
    """Cross-tabulate LDA dominant topics vs KMeans clusters."""
    df = df.copy()
    df['lda_topic']  = [t for t, _ in lda_topics]
    df['km_cluster'] = km_labels

    ct = pd.crosstab(df['lda_topic'], df['km_cluster'])
    plt.figure(figsize=(10, 6))
    sns.heatmap(ct, cmap='Blues', annot=True, fmt='d', linewidths=0.3)
    plt.title("LDA Topics vs K-Means Clusters (Document Counts)")
    plt.xlabel("K-Means Cluster"); plt.ylabel("LDA Topic")
    plt.tight_layout()
    plt.savefig("lda_vs_kmeans.png", dpi=150, bbox_inches='tight')
    plt.show(); print("[INFO] Saved lda_vs_kmeans.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    DATA_PATH = "social-media-release.csv"
    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] Loaded {len(df):,} rows.")

    # Preprocess
    token_lists, joined = prepare_corpus(df)

    # ── Strategy 1: LDA ──
    print("\n" + "="*60 + "\nSTRATEGY 1: LDA Topic Modelling\n" + "="*60)

    # Tune n_topics
    best_k_lda, _ = tune_lda_n_topics(token_lists, topic_range=range(5, 21, 5))

    # Train best LDA
    lda, dictionary, corpus, cv = train_lda(token_lists, n_topics=best_k_lda, passes=15)
    print_lda_topics(lda)

    doc_topics = get_doc_topics(lda, corpus, best_k_lda)
    df_lda = plot_lda_topic_distribution(df, doc_topics)

    # Save LDA
    with open(LDA_SAVE, 'wb') as f:
        pickle.dump({'lda': lda, 'dictionary': dictionary, 'n_topics': best_k_lda}, f)
    print(f"[INFO] LDA model saved to {LDA_SAVE}")

    # ── Strategy 2: TF-IDF + K-Means ──
    print("\n" + "="*60 + "\nSTRATEGY 2: TF-IDF + K-Means Clustering\n" + "="*60)

    best_k_km = tune_kmeans_k(joined, k_range=range(5, 21, 5))
    vectorizer, km, km_labels, sil = train_kmeans(joined, n_clusters=best_k_km)
    plot_kmeans_topics(df, km_labels, vectorizer, km)

    # Save KMeans
    with open(KMEANS_SAVE, 'wb') as f:
        pickle.dump({'km': km, 'vectorizer': vectorizer, 'n_clusters': best_k_km}, f)
    with open(TFIDF_SAVE, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"[INFO] K-Means model saved to {KMEANS_SAVE}")

    # ── Cross-method comparison ──
    compare_methods(df, doc_topics, km_labels)

    # ── Summary stats ──
    print("\n" + "="*60)
    print("TOPIC DISCOVERY SUMMARY")
    print("="*60)
    print(f"LDA  - best n_topics: {best_k_lda},  C_V coherence: {cv:.4f}")
    print(f"KMeans - best k: {best_k_km},  silhouette: {sil:.4f}")

    # Save enriched dataframe
    df_lda['km_cluster'] = km_labels
    df_lda.to_csv("social_media_with_topics.csv", index=False)
    print("[INFO] Saved social_media_with_topics.csv")

    print("\n[DONE] Task 2 - Topic Discovery complete.")


# ─────────────────────────────────────────────
# DEMO INFERENCE
# ─────────────────────────────────────────────
def demo_topics(texts, lda_path=LDA_SAVE, km_path=KMEANS_SAVE):
    """
    Load saved models and analyse topics in new text inputs.
    Call during bench demonstration.
    """
    from nlp_preprocessing import preprocess_series

    with open(lda_path, 'rb') as f:
        lda_data = pickle.load(f)
    with open(km_path, 'rb') as f:
        km_data = pickle.load(f)

    lda_model  = lda_data['lda']
    dictionary = lda_data['dictionary']
    km_model   = km_data['km']
    vectorizer = km_data['vectorizer']

    token_lists = preprocess_series(pd.Series(texts), remove_stopwords=True,
                                    pos_filter=True, join=False)
    joined = token_lists.apply(lambda t: ' '.join(t))

    print("\n--- LDA Topics ---")
    for i, tokens in enumerate(token_lists):
        bow = dictionary.doc2bow(tokens)
        topic_probs = sorted(lda_model.get_document_topics(bow), key=lambda x: -x[1])
        top_topic   = topic_probs[0][0]
        top_prob    = topic_probs[0][1]
        top_words   = [w for w, _ in lda_model.show_topic(top_topic, topn=5)]
        print(f"  Text {i}: Topic {top_topic} (p={top_prob:.3f})  words: {top_words}")
        print(f"          \"{texts[i][:80]}\"")

    print("\n--- K-Means Clusters ---")
    X = normalize(vectorizer.transform(joined))
    clusters = km_model.predict(X)
    terms = vectorizer.get_feature_names_out()
    for i, c in enumerate(clusters):
        top_words = [terms[j] for j in km_model.cluster_centers_[c].argsort()[::-1][:5]]
        print(f"  Text {i}: Cluster {c}  top words: {top_words}")
        print(f"          \"{texts[i][:80]}\"")


if __name__ == "__main__":
    main()
