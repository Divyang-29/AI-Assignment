"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - Task 1.1: Multi-Layer Perceptron (MLP) for Fake Document Detection

Architecture choices:
  - Input  : TF-IDF feature vectors (max_features=10 000)
  - Hidden : 2 hidden layers with ReLU activations + Dropout + BatchNorm
  - Output : 1 neuron with Sigmoid (binary classification: real=1, fake=0)

Tuned hyperparameters (3 required):
  1. hidden_dim      - number of neurons per hidden layer
  2. dropout_rate    - dropout probability for regularisation
  3. learning_rate   - Adam optimiser step size
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, confusion_matrix, classification_report,
                              roc_auc_score, roc_curve)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Import our preprocessing utilities
import sys, importlib
sys.path.insert(0, os.path.dirname(__file__))
from nlp_preprocessing import preprocess_series, build_combined_text

# ---------------------------------------------
# CONFIG
# ---------------------------------------------
SEED          = 42
TEST_SIZE     = 0.15
VAL_SIZE      = 0.15          # fraction of remaining data after test split
MAX_FEATURES  = 10_000
EPOCHS        = 30
BATCH_SIZE    = 256
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_SAVE    = "best_mlp_model.pt"
VECTORIZER_SAVE = "tfidf_vectorizer.pkl"

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"[INFO] Using device: {DEVICE}")


# ---------------------------------------------
# MLP MODEL
# ---------------------------------------------
class MLPClassifier(nn.Module):
    """
    Multi-Layer Perceptron for binary text classification.

    Architecture
    ------------
    Input  ->  Linear(input_dim, hidden_dim)  ->  BatchNorm  ->  ReLU  ->  Dropout
           ->  Linear(hidden_dim, hidden_dim // 2)  ->  BatchNorm  ->  ReLU  ->  Dropout
           ->  Linear(hidden_dim // 2, 1)  ->  Sigmoid

    Design rationale:
      * 2 hidden layers provide enough capacity to learn non-linear feature
        combinations from TF-IDF without over-fitting on this size dataset.
      * BatchNorm stabilises training and reduces sensitivity to weight init.
      * Dropout prevents co-adaptation of neurons (regularisation).
      * Sigmoid output for binary cross-entropy loss.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout_rate: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Layer 2
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Output
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------
# TRAINING LOOP
# ---------------------------------------------
def train_epoch(model, loader, criterion, optimiser):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimiser.zero_grad()
        preds = model(X_batch)
        loss  = criterion(preds, y_batch)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * len(y_batch)
        correct    += ((preds >= 0.5).float() == y_batch).sum().item()
        total      += len(y_batch)
    return total_loss / total, correct / total


def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            preds  = model(X_batch)
            loss   = criterion(preds, y_batch)
            total_loss += loss.item() * len(y_batch)
            binary = (preds >= 0.5).float()
            correct += (binary == y_batch).sum().item()
            total   += len(y_batch)
            all_preds.extend(binary.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return total_loss / total, correct / total, f1


def train_model(model, train_loader, val_loader, epochs, lr):
    criterion  = nn.BCELoss()
    optimiser  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'val_f1': []}
    best_val_f1   = 0.0
    best_state    = None
    patience_cnt  = 0
    EARLY_STOP    = 8

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimiser)
        vl_loss, vl_acc, vl_f1 = eval_epoch(model, val_loader, criterion)
        scheduler.step(vl_loss)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)
        history['val_f1'].append(vl_f1)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                  f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}  F1: {vl_f1:.4f}")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= EARLY_STOP:
                print(f"  [Early stop] No improvement for {EARLY_STOP} epochs.")
                break

    model.load_state_dict(best_state)
    return history


# ---------------------------------------------
# EVALUATION
# ---------------------------------------------
def evaluate_model(model, loader, split_name="Test"):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            probs   = model(X_batch).cpu().numpy()
            preds   = (probs >= 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())

    print(f"\n{'-'*50}")
    print(f"EVALUATION ON {split_name.upper()} SET")
    print(f"{'-'*50}")
    print(classification_report(all_labels, all_preds, target_names=['Fake', 'Real']))
    print(f"ROC-AUC: {roc_auc_score(all_labels, all_probs):.4f}")
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_results(history: dict, labels, preds, probs, title_suffix="Baseline"):
    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3)

    # Learning curves
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(history['train_loss'], label='Train Loss', color='#3498db')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='#e74c3c')
    ax1.set_title(f"Loss Curves - {title_suffix}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss"); ax1.legend()

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(history['train_acc'], label='Train Acc', color='#3498db')
    ax2.plot(history['val_acc'],   label='Val Acc',   color='#e74c3c')
    ax2.set_title(f"Accuracy Curves - {title_suffix}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend()

    # Confusion matrix
    ax3 = fig.add_subplot(gs[2])
    cm = confusion_matrix(labels, preds)
    sns_kws = dict(annot=True, fmt='d', cmap='Blues', ax=ax3,
                   xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    import seaborn as sns
    sns.heatmap(cm, **sns_kws)
    ax3.set_title(f"Confusion Matrix - {title_suffix}")
    ax3.set_xlabel("Predicted"); ax3.set_ylabel("Actual")

    plt.tight_layout()
    fname = f"mlp_{title_suffix.replace(' ', '_').lower()}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[INFO] Saved {fname}")


# ---------------------------------------------
# HYPERPARAMETER TUNING
# ---------------------------------------------
def hyperparameter_tuning(X_train_t, y_train_t, X_val_t, y_val_t, input_dim):
    """
    Grid search over 3 hyperparameters:
      1. hidden_dim     : [128, 256, 512]
      2. dropout_rate   : [0.2, 0.3, 0.5]
      3. learning_rate  : [1e-4, 5e-4, 1e-3]

    We tune one hyperparameter at a time (keeping the others at default)
    to keep the total number of experiments manageable, then combine the
    best values.
    """
    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t,   y_val_t)
    t_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    v_loader = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    TUNE_EPOCHS = 15   # fewer epochs for speed during search

    results = {}

    # ---- 1. hidden_dim ----
    print("\n" + "=" * 60)
    print("TUNING: hidden_dim (dropout=0.3, lr=5e-4)")
    print("=" * 60)
    hd_vals = [64, 128, 256, 512]
    hd_scores = {}
    for hd in hd_vals:
        model = MLPClassifier(input_dim, hidden_dim=hd, dropout_rate=0.3).to(DEVICE)
        h = train_model(model, t_loader, v_loader, TUNE_EPOCHS, lr=5e-4)
        best_f1 = max(h['val_f1'])
        print(f"  hidden_dim={hd:<4d}  best_val_F1={best_f1:.4f}")
        hd_scores[hd] = best_f1
    best_hd = max(hd_scores, key=hd_scores.get)
    results['hidden_dim'] = hd_scores
    print(f"  -> Best hidden_dim: {best_hd}")

    # ---- 2. dropout_rate ----
    print("\n" + "=" * 60)
    print(f"TUNING: dropout_rate (hidden_dim={best_hd}, lr=5e-4)")
    print("=" * 60)
    dr_vals = [0.1, 0.2, 0.3, 0.5]
    dr_scores = {}
    for dr in dr_vals:
        model = MLPClassifier(input_dim, hidden_dim=best_hd, dropout_rate=dr).to(DEVICE)
        h = train_model(model, t_loader, v_loader, TUNE_EPOCHS, lr=5e-4)
        best_f1 = max(h['val_f1'])
        print(f"  dropout={dr:.1f}  best_val_F1={best_f1:.4f}")
        dr_scores[dr] = best_f1
    best_dr = max(dr_scores, key=dr_scores.get)
    results['dropout_rate'] = dr_scores
    print(f"  -> Best dropout_rate: {best_dr}")

    # ---- 3. learning_rate ----
    print("\n" + "=" * 60)
    print(f"TUNING: learning_rate (hidden_dim={best_hd}, dropout={best_dr})")
    print("=" * 60)
    lr_vals = [1e-4, 3e-4, 5e-4, 1e-3, 3e-3]
    lr_scores = {}
    for lr in lr_vals:
        model = MLPClassifier(input_dim, hidden_dim=best_hd, dropout_rate=best_dr).to(DEVICE)
        h = train_model(model, t_loader, v_loader, TUNE_EPOCHS, lr=lr)
        best_f1 = max(h['val_f1'])
        print(f"  lr={lr:.0e}  best_val_F1={best_f1:.4f}")
        lr_scores[lr] = best_f1
    best_lr = max(lr_scores, key=lr_scores.get)
    results['learning_rate'] = lr_scores
    print(f"  -> Best learning_rate: {best_lr}")

    # -- Plot tuning results --
    _plot_tuning(results)

    return best_hd, best_dr, best_lr


def _plot_tuning(results: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles     = ['Hidden Dim', 'Dropout Rate', 'Learning Rate']
    for ax, (param, scores), title in zip(axes, results.items(), titles):
        keys = [str(k) for k in scores.keys()]
        vals = list(scores.values())
        bars = ax.bar(keys, vals, color='#3498db', edgecolor='black')
        ax.set_title(f"Val F1 vs {title}")
        ax.set_xlabel(param); ax.set_ylabel("Val F1")
        ax.set_ylim(max(0, min(vals) - 0.05), min(1.0, max(vals) + 0.05))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{v:.3f}", ha='center', va='bottom', fontsize=8)
        # mark best
        best_idx = vals.index(max(vals))
        bars[best_idx].set_color('#e74c3c')
    fig.suptitle("MLP Hyperparameter Tuning Results", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("mlp_hyperparameter_tuning.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved mlp_hyperparameter_tuning.png")


# ---------------------------------------------
# MAIN
# ---------------------------------------------
def main():
    import pickle

    # -- Load data --
    DATA_PATH = "social-media-release.csv"
    print("[INFO] Loading data ...")
    df = pd.read_csv(DATA_PATH)

    # -- Encode labels --
    le = LabelEncoder()
    y  = le.fit_transform(df['class_label'].astype(str).str.upper())
    print(f"[INFO] Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print(f"[INFO] Class balance: {np.bincount(y)}")

    # -- Preprocess text --
    raw_text = build_combined_text(df, strategy='post_only')
    print("[INFO] Running NLP preprocessing (this may take a few minutes) ...")
    text_tokens = preprocess_series(raw_text, remove_stopwords=True, pos_filter=False, join=True)

    # -- Train / Val / Test split --
    # First split off held-out test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        text_tokens, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    # Then split train into train + val
    val_fraction = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction, random_state=SEED, stratify=y_trainval)

    print(f"\n[INFO] Data splits:")
    print(f"  Train : {len(X_train):,}  ({len(X_train)/len(df):.1%})")
    print(f"  Val   : {len(X_val):,}  ({len(X_val)/len(df):.1%})")
    print(f"  Test  : {len(X_test):,}  ({len(X_test)/len(df):.1%})")

    # -- TF-IDF vectorisation --
    print(f"\n[INFO] Building TF-IDF vectors (max_features={MAX_FEATURES}) ...")
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),         # unigrams + bigrams
        sublinear_tf=True,          # log(1+tf) scaling
        min_df=3,                   # ignore very rare terms
        max_df=0.95                 # ignore near-universal terms
    )
    X_train_tfidf = vectorizer.fit_transform(X_train).toarray().astype(np.float32)
    X_val_tfidf   = vectorizer.transform(X_val).toarray().astype(np.float32)
    X_test_tfidf  = vectorizer.transform(X_test).toarray().astype(np.float32)

    # Save vectorizer for demo
    with open(VECTORIZER_SAVE, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"[INFO] Saved TF-IDF vectorizer to {VECTORIZER_SAVE}")

    # Convert to tensors
    def to_tensor(X, y):
        return (torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32))

    X_tr_t, y_tr_t = to_tensor(X_train_tfidf, y_train)
    X_vl_t, y_vl_t = to_tensor(X_val_tfidf,   y_val)
    X_te_t, y_te_t = to_tensor(X_test_tfidf,  y_test)

    input_dim = X_tr_t.shape[1]
    print(f"[INFO] Input dimension: {input_dim}")

    # -- Baseline MLP --
    print("\n" + "=" * 60)
    print("TRAINING BASELINE MLP (hidden=256, dropout=0.3, lr=5e-4)")
    print("=" * 60)
    baseline_model = MLPClassifier(input_dim, hidden_dim=256, dropout_rate=0.3).to(DEVICE)
    train_ds = TensorDataset(X_tr_t, y_tr_t)
    val_ds   = TensorDataset(X_vl_t, y_vl_t)
    test_ds  = TensorDataset(X_te_t, y_te_t)
    tr_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    vl_loader = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    te_loader = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    base_history = train_model(baseline_model, tr_loader, vl_loader, EPOCHS, lr=5e-4)
    labels, preds, probs = evaluate_model(baseline_model, te_loader, "Test (Baseline MLP)")
    plot_results(base_history, labels, preds, probs, title_suffix="MLP Baseline")

    # -- Hyperparameter tuning --
    best_hd, best_dr, best_lr = hyperparameter_tuning(X_tr_t, y_tr_t, X_vl_t, y_vl_t, input_dim)

    # -- Best MLP --
    print("\n" + "=" * 60)
    print(f"TRAINING BEST MLP (hidden={best_hd}, dropout={best_dr}, lr={best_lr:.0e})")
    print("=" * 60)
    best_model = MLPClassifier(input_dim, hidden_dim=best_hd, dropout_rate=best_dr).to(DEVICE)
    best_history = train_model(best_model, tr_loader, vl_loader, EPOCHS, lr=best_lr)

    # Evaluate on both train and test
    print("\n>>> TRAIN SET performance (best MLP):")
    evaluate_model(best_model, tr_loader, "Train")
    print("\n>>> TEST SET performance (best MLP):")
    labels_best, preds_best, probs_best = evaluate_model(best_model, te_loader, "Test (Best MLP)")
    plot_results(best_history, labels_best, preds_best, probs_best, title_suffix="MLP Best")

    # Save best model
    torch.save({
        'model_state_dict' : best_model.state_dict(),
        'input_dim'        : input_dim,
        'hidden_dim'       : best_hd,
        'dropout_rate'     : best_dr,
        'label_encoder'    : le.classes_.tolist(),
    }, MODEL_SAVE)
    print(f"\n[INFO] Best MLP model saved to {MODEL_SAVE}")

    # Save split indices for reproducibility
    split_info = {
        'test_size' : TEST_SIZE,
        'val_size'  : VAL_SIZE,
        'seed'      : SEED,
        'n_train'   : len(X_train),
        'n_val'     : len(X_val),
        'n_test'    : len(X_test),
    }
    with open("mlp_split_info.json", 'w') as f:
        json.dump(split_info, f, indent=2)

    print("\n[DONE] Task 1.1 - MLP complete.")


# ---------------------------------------------
# DEMO INFERENCE (used during demonstration)
# ---------------------------------------------
def demo_predict(texts: list, model_path: str = MODEL_SAVE, vectorizer_path: str = VECTORIZER_SAVE):
    """
    Load saved MLP and predict on a list of raw text strings.
    Call this during the bench demonstration.
    """
    import pickle
    from nlp_preprocessing import preprocess_series
    import pandas as pd

    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)

    checkpoint = torch.load(model_path, map_location='cpu')
    model = MLPClassifier(checkpoint['input_dim'],
                          checkpoint['hidden_dim'],
                          checkpoint['dropout_rate'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Preprocess
    series = pd.Series(texts)
    processed = preprocess_series(series, join=True)
    X = vectorizer.transform(processed).toarray().astype(np.float32)
    X_t = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        probs = model(X_t).numpy()

    labels = checkpoint['label_encoder']
    for text, prob in zip(texts, probs):
        label = labels[1] if prob >= 0.5 else labels[0]
        print(f"  [{label}] (p={prob:.3f})  {text[:80]}...")


if __name__ == "__main__":
    main()
