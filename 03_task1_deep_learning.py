"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - Task 1.2: Deep Learning Neural Network for Fake Document Detection

Architecture: TextCNN
  - Embedding layer (trainable, 100-d)
  - Parallel Conv1d with kernels {2,3,4} to capture bigram/trigram/4-gram features
  - Global max-pooling per kernel
  - Dropout -> FC(64) -> ReLU -> FC(1) -> Sigmoid

Tuned hyperparameters:
  1. num_filters   - feature maps per kernel size
  2. dropout_rate  - dropout on pooled vector 
  3. learning_rate - Adam step size
"""

import os, json, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, f1_score,
                              confusion_matrix, roc_auc_score)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from nlp_preprocessing import preprocess_series, build_combined_text

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEED        = 42
TEST_SIZE   = 0.15
VAL_SIZE    = 0.15
EPOCHS      = 15
BATCH_SIZE  = 2048        # ← increased from 512 (fewer batches per epoch = faster)
EMBED_DIM   = 100
MAX_VOCAB   = 30_000
MAX_SEQ_LEN = 100
DEVICE      = torch.device('cpu')   # ← forced CPU (MPS Conv1d is slower in practice)
MODEL_SAVE  = "best_dl_model.pt"
VOCAB_SAVE  = "dl_vocab.json"

torch.manual_seed(SEED); np.random.seed(SEED)
print(f"[INFO] Using device: {DEVICE}")


# ─────────────────────────────────────────────
# VOCABULARY
# ─────────────────────────────────────────────
class Vocabulary:
    PAD = '<PAD>'; UNK = '<UNK>'

    def __init__(self, max_size=MAX_VOCAB):
        self.max_size = max_size
        self.word2idx = {self.PAD: 0, self.UNK: 1}

    def build(self, token_lists):
        from collections import Counter
        freq = Counter(t for tl in token_lists for t in tl)
        for word, _ in freq.most_common(self.max_size - 2):
            self.word2idx[word] = len(self.word2idx)
        print(f"[Vocab] Size: {len(self.word2idx):,}")

    def encode(self, tokens, max_len=MAX_SEQ_LEN):
        ids = [self.word2idx.get(t, 1) for t in tokens[:max_len]]
        return ids + [0] * (max_len - len(ids))

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.word2idx, f)

    @classmethod
    def load(cls, path):
        v = cls()
        with open(path) as f:
            v.word2idx = json.load(f)
        return v


# ─────────────────────────────────────────────
# TEXT CNN MODEL
# ─────────────────────────────────────────────
class TextCNN(nn.Module):
    """
    Multi-kernel 1-D CNN for binary text classification.

    Design rationale:
      - Kernels 2,3,4 capture local n-gram features at multiple scales.
      - Global max-pool produces a fixed-size representation independent
        of input sequence length - important for variable-length posts.
      - BatchNorm on embedding output stabilises gradients.
      - Two-layer FC head with ReLU improves non-linear classification capacity.
    """
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_filters=128,
                 kernel_sizes=(2, 3, 4), dropout_rate=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(num_filters * len(kernel_sizes), 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)   # (B, E, L)
        pooled = [F.max_pool1d(F.relu(conv(emb)), conv(emb).size(2)).squeeze(2)
                  for conv in self.convs]
        cat = torch.cat(pooled, dim=1)
        cat = self.dropout(cat)
        return torch.sigmoid(self.fc2(F.relu(self.fc1(cat)))).squeeze(-1)


# ─────────────────────────────────────────────
# TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimiser=None):
    training = optimiser is not None
    model.train() if training else model.eval()
    total_loss = correct = total = 0
    all_preds = []; all_labels = []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            pred = model(X)
            loss = criterion(pred, y)
            if training:
                optimiser.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            total_loss += loss.item() * len(y)
            binary = (pred >= 0.5).float()
            correct += (binary == y).sum().item(); total += len(y)
            all_preds.extend(binary.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return total_loss / total, correct / total, f1


def train_model(model, tr_loader, vl_loader, epochs, lr):
    crit = nn.BCELoss()
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    hist = {k: [] for k in ['train_loss','val_loss','train_acc','val_acc','val_f1']}
    best_f1 = 0; best_state = None; patience = 0; ES = 5  # ← reduced from 8

    t0 = time.time()
    for ep in range(1, epochs + 1):
        ep_t = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, tr_loader, crit, opt)
        vl_loss, vl_acc, vl_f1 = run_epoch(model, vl_loader, crit)
        sched.step(vl_loss)
        for k, v in zip(hist, [tr_loss, vl_loss, tr_acc, vl_acc, vl_f1]):
            hist[k].append(v)
        elapsed = time.time() - ep_t
        remaining = elapsed * (epochs - ep)
        print(f"  Ep {ep:3d}/{epochs}  TrLoss={tr_loss:.4f} TrAcc={tr_acc:.4f}  "
              f"VlLoss={vl_loss:.4f} VlAcc={vl_acc:.4f} VlF1={vl_f1:.4f}  "
              f"[{elapsed:.1f}s/ep, ~{remaining/60:.1f}min left]")
        if vl_f1 > best_f1:
            best_f1 = vl_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= ES:
                print(f"  [Early stop] patience={ES}"); break
    print(f"  [Total training time: {(time.time()-t0)/60:.1f} min]")
    model.load_state_dict(best_state)
    return hist


def full_eval(model, loader, name="Test"):
    model.eval()
    all_preds = []; all_probs = []; all_labels = []
    with torch.no_grad():
        for X, y in loader:
            p = model(X.to(DEVICE)).cpu().numpy()
            all_probs.extend(p)
            all_preds.extend((p >= 0.5).astype(int))
            all_labels.extend(y.numpy())
    print(f"\n{'='*50}\nEVALUATION: {name}\n{'='*50}")
    print(classification_report(all_labels, all_preds, target_names=['Fake','Real']))
    print(f"ROC-AUC: {roc_auc_score(all_labels, all_probs):.4f}")
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_results(hist, labels, preds, tag="Baseline"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(hist['train_loss'], label='Train', color='#3498db')
    axes[0].plot(hist['val_loss'],   label='Val',   color='#e74c3c')
    axes[0].set_title(f"Loss - {tag}"); axes[0].legend()
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE Loss")

    axes[1].plot(hist['train_acc'], label='Train', color='#3498db')
    axes[1].plot(hist['val_acc'],   label='Val',   color='#e74c3c')
    axes[1].set_title(f"Accuracy - {tag}"); axes[1].legend()
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")

    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[2],
                xticklabels=['Fake','Real'], yticklabels=['Fake','Real'])
    axes[2].set_title(f"Confusion Matrix - {tag}")
    axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")

    plt.tight_layout()
    fname = f"dl_{tag.replace(' ','_').lower()}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved {fname}")


# ─────────────────────────────────────────────
# HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
def tune(tr_loader, vl_loader, vocab_size):
    TE = 3          # ← reduced from 6 (enough to compare, much faster)
    results = {}

    print("\n" + "="*60 + "\nTUNING: num_filters\n" + "="*60)
    nf_scores = {}
    for nf in [64, 128]:
        print(f"\n  → Training with num_filters={nf} ...")
        t0 = time.time()
        m = TextCNN(vocab_size, num_filters=nf, dropout_rate=0.5).to(DEVICE)
        h = train_model(m, tr_loader, vl_loader, TE, lr=1e-3)
        f = max(h['val_f1']); nf_scores[nf] = f
        print(f"  num_filters={nf}  best_F1={f:.4f}  [{(time.time()-t0)/60:.1f}min]")
    best_nf = max(nf_scores, key=nf_scores.get)
    results['num_filters'] = nf_scores
    print(f"\n  ✓ Best num_filters = {best_nf}")

    print("\n" + "="*60 + f"\nTUNING: dropout_rate (nf={best_nf})\n" + "="*60)
    dr_scores = {}
    for dr in [0.3, 0.5]:
        print(f"\n  → Training with dropout={dr} ...")
        t0 = time.time()
        m = TextCNN(vocab_size, num_filters=best_nf, dropout_rate=dr).to(DEVICE)
        h = train_model(m, tr_loader, vl_loader, TE, lr=1e-3)
        f = max(h['val_f1']); dr_scores[dr] = f
        print(f"  dropout={dr}  best_F1={f:.4f}  [{(time.time()-t0)/60:.1f}min]")
    best_dr = max(dr_scores, key=dr_scores.get)
    results['dropout_rate'] = dr_scores
    print(f"\n  ✓ Best dropout_rate = {best_dr}")

    print("\n" + "="*60 + f"\nTUNING: learning_rate (nf={best_nf}, dr={best_dr})\n" + "="*60)
    lr_scores = {}
    for lr in [5e-4, 1e-3]:
        print(f"\n  → Training with lr={lr:.0e} ...")
        t0 = time.time()
        m = TextCNN(vocab_size, num_filters=best_nf, dropout_rate=best_dr).to(DEVICE)
        h = train_model(m, tr_loader, vl_loader, TE, lr=lr)
        f = max(h['val_f1']); lr_scores[lr] = f
        print(f"  lr={lr:.0e}  best_F1={f:.4f}  [{(time.time()-t0)/60:.1f}min]")
    best_lr = max(lr_scores, key=lr_scores.get)
    results['learning_rate'] = lr_scores
    print(f"\n  ✓ Best learning_rate = {best_lr:.0e}")

    # Plot tuning
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ['Num Filters', 'Dropout Rate', 'Learning Rate']
    for ax, (param, scores), title in zip(axes, results.items(), titles):
        keys = [str(k) for k in scores]; vals = list(scores.values())
        bars = ax.bar(keys, vals, color='#e67e22', edgecolor='black')
        ax.set_title(f"Val F1 vs {title}"); ax.set_xlabel(param); ax.set_ylabel("Val F1")
        ax.set_ylim(max(0, min(vals)-0.05), min(1.0, max(vals)+0.05))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                    f"{v:.3f}", ha='center', va='bottom', fontsize=8)
        bars[vals.index(max(vals))].set_color('#c0392b')
    fig.suptitle("TextCNN Hyperparameter Tuning", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("dl_hyperparameter_tuning.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved dl_hyperparameter_tuning.png")

    return best_nf, best_dr, best_lr


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    total_start = time.time()

    df = pd.read_csv("social-media-release.csv")
    le = LabelEncoder()
    y  = le.fit_transform(df['class_label'].astype(str).str.upper())

    raw = build_combined_text(df, strategy='post_only')
    print("[INFO] Preprocessing ...")
    tokens = preprocess_series(raw, remove_stopwords=True, pos_filter=False, join=False)

    Xtrv, Xte, ytrv, yte = train_test_split(tokens, y, test_size=TEST_SIZE,
                                             random_state=SEED, stratify=y)
    vf = VAL_SIZE / (1 - TEST_SIZE)
    Xtr, Xvl, ytr, yvl = train_test_split(Xtrv, ytrv, test_size=vf,
                                           random_state=SEED, stratify=ytrv)

    print(f"[INFO] Splits - Train:{len(Xtr):,} Val:{len(Xvl):,} Test:{len(Xte):,}")

    vocab = Vocabulary(); vocab.build(Xtr); vocab.save(VOCAB_SAVE)
    vs = len(vocab.word2idx)

    def make_loader(toks, labels, shuffle):
        seqs = [vocab.encode(t) for t in toks]
        ds = TensorDataset(torch.tensor(seqs, dtype=torch.long),
                           torch.tensor(labels, dtype=torch.float32))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          num_workers=0, pin_memory=False)

    tr_l = make_loader(Xtr, ytr, True)
    vl_l = make_loader(Xvl, yvl, False)
    te_l = make_loader(Xte, yte, False)

    # ── Baseline ──
    print("\n" + "="*60 + "\nBASELINE TextCNN (filters=128, drop=0.5, lr=1e-3)\n" + "="*60)
    base = TextCNN(vs, num_filters=128, dropout_rate=0.5).to(DEVICE)
    bh   = train_model(base, tr_l, vl_l, EPOCHS, lr=1e-3)
    bl, bp, _ = full_eval(base, te_l, "Baseline Test")
    plot_results(bh, bl, bp, "DL Baseline")

    # ── Tune ──
    best_nf, best_dr, best_lr = tune(tr_l, vl_l, vs)

    # ── Best model ──
    print(f"\n" + "="*60 + f"\nBEST TextCNN (nf={best_nf}, dr={best_dr}, lr={best_lr:.0e})\n" + "="*60)
    best = TextCNN(vs, num_filters=best_nf, dropout_rate=best_dr).to(DEVICE)
    besh = train_model(best, tr_l, vl_l, EPOCHS, lr=best_lr)

    print("\n>>> TRAIN performance:")
    full_eval(best, tr_l, "Train")
    print("\n>>> TEST performance:")
    tl, tp, _ = full_eval(best, te_l, "Best CNN Test")
    plot_results(besh, tl, tp, "DL Best")

    torch.save({
        'model_state_dict': best.state_dict(),
        'vocab_size': vs, 'embed_dim': EMBED_DIM,
        'num_filters': best_nf, 'dropout_rate': best_dr,
        'max_seq_len': MAX_SEQ_LEN, 'label_encoder': le.classes_.tolist(),
    }, MODEL_SAVE)
    print(f"\n[INFO] Best DL model saved to {MODEL_SAVE}")
    print(f"[DONE] Task 1.2 complete. Total time: {(time.time()-total_start)/60:.1f} min")


# ─────────────────────────────────────────────
# DEMO INFERENCE
# ─────────────────────────────────────────────
def demo_predict(texts, model_path=MODEL_SAVE, vocab_path=VOCAB_SAVE):
    """Load saved CNN and predict - use during bench demonstration."""
    from nlp_preprocessing import preprocess_series
    ck = torch.load(model_path, map_location='cpu')
    vocab = Vocabulary.load(vocab_path)
    model = TextCNN(ck['vocab_size'], ck['embed_dim'], ck['num_filters'], dropout_rate=ck['dropout_rate'])
    model.load_state_dict(ck['model_state_dict']); model.eval()
    toks = preprocess_series(pd.Series(texts), join=False)
    seqs = [vocab.encode(t, ck['max_seq_len']) for t in toks]
    X = torch.tensor(seqs, dtype=torch.long)
    with torch.no_grad():
        probs = model(X).numpy()
    labs = ck['label_encoder']
    for text, p in zip(texts, probs):
        print(f"  [{labs[1] if p >= 0.5 else labs[0]}] (p={p:.3f})  \"{text[:80]}\"")


if __name__ == "__main__":
    main()