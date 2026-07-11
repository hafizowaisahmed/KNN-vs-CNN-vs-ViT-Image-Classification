"""
============================================================
COMPARATIVE STUDY: KNN+HOG vs LeNet-5 vs ResNet-18 vs ViT
Handwritten Digit Classification — Complete Project Code
============================================================

INSTALL REQUIREMENTS (run once in terminal):
    pip install scikit-learn scikit-image scipy matplotlib seaborn tensorflow numpy

HOW TO RUN:
    python complete_project_code.py

OUTPUT FILES (saved in same folder):
    results_summary.txt
    fig1_accuracy.png
    fig2_all_metrics.png
    fig3_confusion.png
    fig4_training_curves.png
    fig5_knn_roc.png
    fig6_lenet_roc.png
    fig7_f1_heatmap.png
    fig8_tradeoff.png
"""

# ─────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────
import os
import time
import json
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # suppress TensorFlow logs
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')                        # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from skimage.feature import hog
from skimage.transform import resize
from scipy.ndimage import rotate, shift, gaussian_filter

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# ─────────────────────────────────────────────────────────────
# OUTPUT DIRECTORY  — saves all files next to this script
# ─────────────────────────────────────────────────────────────
OUT = os.path.dirname(os.path.abspath(__file__)) + os.sep
print(f"Output folder: {OUT}")

# ═════════════════════════════════════════════════════════════
# STEP 1 — LOAD & AUGMENT DATASET
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 1: Loading and augmenting dataset...")
print("="*60)

digits = load_digits()
X_orig = digits.data.reshape(-1, 8, 8)   # shape: (1797, 8, 8)
y_orig = digits.target                    # shape: (1797,)

# ── Augmentation: 4 rotations + 3 shifts = 7x augmentation ──
X_aug, y_aug = [X_orig], [y_orig]

for angle in [-15, -8, 8, 15]:           # rotations
    X_aug.append(np.array([rotate(img, angle, reshape=False) for img in X_orig]))
    y_aug.append(y_orig)

for dx, dy in [(1, 0), (-1, 0), (0, 1)]: # pixel shifts
    X_aug.append(np.array([shift(img, [dx, dy]) for img in X_orig]))
    y_aug.append(y_orig)

X_all = np.concatenate(X_aug)  # (14376, 8, 8)
y_all = np.concatenate(y_aug)  # (14376,)

# ── Upscale 8x8 → 28x28 (MNIST format) ──────────────────────
print("Upscaling images 8x8 → 28x28 (MNIST format)...")
X_28 = np.array([resize(img, (28, 28), anti_aliasing=True) for img in X_all])

# ── Normalize to [0, 1] ───────────────────────────────────────
X_28 = (X_28 - X_28.min()) / (X_28.max() - X_28.min())
X_28 = X_28.astype(np.float32)
y_all = y_all.astype(np.int32)

print(f"Total samples after augmentation: {len(X_28)}")
print(f"Image shape: {X_28.shape[1]}x{X_28.shape[2]} = {X_28.shape[1]*X_28.shape[2]} features")

# ── Train / Test Split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_28, y_all, test_size=0.20, random_state=42, stratify=y_all
)
print(f"Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
print(f"Classes: {np.unique(y_all).tolist()}")


# ═════════════════════════════════════════════════════════════
# STEP 2 — RESULTS STORAGE
# ═════════════════════════════════════════════════════════════
results = {}

def evaluate_and_store(name, y_true, y_pred, train_time, inf_time, extra=None):
    """Compute and store all metrics for a model."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='macro', zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    results[name] = dict(
        accuracy=acc, precision=prec, recall=rec, f1=f1,
        cm=cm, train_time=train_time, inf_time=inf_time,
        y_pred=y_pred, **(extra or {})
    )
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%  Recall: {rec*100:.2f}%  F1: {f1*100:.2f}%")
    print(f"  Train time: {train_time:.2f}s  |  Inference time: {inf_time:.3f}s")


# ═════════════════════════════════════════════════════════════
# STEP 3 — EXPERIMENT A: KNN + HOG
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT A: KNN + HOG (Baseline, k=5)")
print("="*60)

def extract_hog_features(X_set, apply_gaussian=False):
    """
    Extract HOG features from a set of 28x28 images.
    HOG config: 9 orientations, 7x7 pixels/cell, 2x2 cells/block
    Output: (N, 324) feature matrix
    """
    features = []
    for img in X_set:
        img_f = img.astype(np.float32)
        if apply_gaussian:
            img_f = gaussian_filter(img_f, sigma=1)
        feat = hog(
            img_f,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            visualize=False
        )
        features.append(feat)
    return np.array(features)

print("Extracting HOG features from training set...")
X_train_hog = extract_hog_features(X_train)
X_test_hog  = extract_hog_features(X_test)
print(f"HOG feature vector size: {X_train_hog.shape[1]} dimensions")

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
t0 = time.time(); knn.fit(X_train_hog, y_train); t1 = time.time()
t2 = time.time(); knn_pred = knn.predict(X_test_hog); t3 = time.time()
knn_prob = knn.predict_proba(X_test_hog)

evaluate_and_store("KNN+HOG", y_test, knn_pred, t1-t0, t3-t2,
                   extra={'prob': knn_prob})


# ═════════════════════════════════════════════════════════════
# STEP 4 — EXPERIMENT B: LeNet-5
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT B: LeNet-5 CNN")
print("="*60)

# Reshape images for Keras: (N, 28, 28, 1)
X_train_4d = X_train[..., np.newaxis]
X_test_4d  = X_test[...,  np.newaxis]

# ── Build LeNet-5 architecture ────────────────────────────────
lenet = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    # Block 1
    tf.keras.layers.Conv2D(6, kernel_size=5, activation='tanh', padding='same'),
    tf.keras.layers.AveragePooling2D(pool_size=2),
    # Block 2
    tf.keras.layers.Conv2D(16, kernel_size=5, activation='tanh'),
    tf.keras.layers.AveragePooling2D(pool_size=2),
    # Classifier
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(120, activation='tanh'),
    tf.keras.layers.Dense(84,  activation='tanh'),
    tf.keras.layers.Dense(10,  activation='softmax'),
], name='LeNet5')

lenet.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print(f"LeNet-5 total parameters: {lenet.count_params():,}")

# ── Train ─────────────────────────────────────────────────────
t0 = time.time()
lenet_history = lenet.fit(
    X_train_4d, y_train,
    epochs=25,
    batch_size=64,
    validation_split=0.10,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, verbose=1)
    ]
)
t1 = time.time()

# ── Evaluate ──────────────────────────────────────────────────
t2 = time.time()
lenet_prob = lenet.predict(X_test_4d, verbose=0)
t3 = time.time()
lenet_pred = np.argmax(lenet_prob, axis=1)

evaluate_and_store("LeNet-5", y_test, lenet_pred, t1-t0, t3-t2,
                   extra={'history': lenet_history.history, 'prob': lenet_prob})


# ═════════════════════════════════════════════════════════════
# STEP 5 — EXPERIMENT C: ResNet-18 (Lightweight)
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT C: ResNet-18 (Lightweight CNN)")
print("="*60)

# ── Build ResNet-18 inspired architecture ─────────────────────
resnet_inp = tf.keras.layers.Input(shape=(28, 28, 1))
x = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')(resnet_inp)
x = tf.keras.layers.MaxPooling2D(2)(x)
x = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(x)
x = tf.keras.layers.MaxPooling2D(2)(x)
x = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(x)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(64, activation='relu')(x)
x = tf.keras.layers.Dropout(0.30)(x)
resnet_out = tf.keras.layers.Dense(10, activation='softmax')(x)

resnet = tf.keras.Model(resnet_inp, resnet_out, name='ResNet18_lite')
resnet.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print(f"ResNet-18 total parameters: {resnet.count_params():,}")

# ── Train ─────────────────────────────────────────────────────
t0 = time.time()
resnet_history = resnet.fit(
    X_train_4d, y_train,
    epochs=25,
    batch_size=128,
    validation_split=0.10,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, verbose=1)
    ]
)
t1 = time.time()

# ── Evaluate ──────────────────────────────────────────────────
t2 = time.time()
resnet_prob = resnet.predict(X_test_4d, verbose=0)
t3 = time.time()
resnet_pred = np.argmax(resnet_prob, axis=1)

evaluate_and_store("ResNet-18", y_test, resnet_pred, t1-t0, t3-t2,
                   extra={'history': resnet_history.history, 'prob': resnet_prob})


# ═════════════════════════════════════════════════════════════
# STEP 6 — EXPERIMENT D: Vision Transformer (ViT-lite)
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT D: Vision Transformer (ViT-lite)")
print("="*60)

# ── Custom Keras Layers ───────────────────────────────────────
class PatchEmbedding(tf.keras.layers.Layer):
    """
    Splits 28x28 image into 16 non-overlapping 7x7 patches,
    then linearly projects each patch to embed_dim dimensions.
    """
    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.projection = tf.keras.layers.Dense(embed_dim)

    def call(self, x):
        B = tf.shape(x)[0]
        p = self.patch_size
        # Extract patches: (B, num_patches, patch_size*patch_size)
        patches = tf.image.extract_patches(
            x,
            sizes=[1, p, p, 1],
            strides=[1, p, p, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )
        patches = tf.reshape(patches, [B, -1, p * p])
        return self.projection(patches)   # (B, 16, embed_dim)


class TransformerBlock(tf.keras.layers.Layer):
    """
    Single Transformer encoder block:
    LayerNorm → Multi-Head Self-Attention → residual
    LayerNorm → Feed-Forward (GELU) → residual
    """
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ff = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation='gelu'),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop  = tf.keras.layers.Dropout(dropout)

    def call(self, x, training=False):
        # Self-attention + residual
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop(attn_out, training=training))
        # Feed-forward + residual
        ff_out = self.ff(x)
        return self.norm2(x + self.drop(ff_out, training=training))


# ── Build ViT-lite ────────────────────────────────────────────
# 28x28 image → 16 patches of 7x7 → 32-dim embeddings
PATCH_SIZE  = 7
EMBED_DIM   = 32
NUM_PATCHES = (28 // PATCH_SIZE) ** 2   # 16
NUM_HEADS   = 2
FF_DIM      = 64

vit_inp = tf.keras.layers.Input(shape=(28, 28, 1))

# Patch embedding
patches  = PatchEmbedding(PATCH_SIZE, EMBED_DIM)(vit_inp)

# Positional encoding (learnable)
positions = tf.range(NUM_PATCHES)
pos_emb   = tf.keras.layers.Embedding(NUM_PATCHES, EMBED_DIM)(positions)
x = patches + pos_emb

# Transformer blocks
x = TransformerBlock(EMBED_DIM, NUM_HEADS, FF_DIM, dropout=0.1)(x)
x = TransformerBlock(EMBED_DIM, NUM_HEADS, FF_DIM, dropout=0.1)(x)

# Classification head
x = tf.keras.layers.GlobalAveragePooling1D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
x = tf.keras.layers.Dense(32, activation='gelu')(x)
vit_out = tf.keras.layers.Dense(10, activation='softmax')(x)

vit = tf.keras.Model(vit_inp, vit_out, name='ViT_lite')
vit.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print(f"ViT-lite total parameters: {vit.count_params():,}")

# ── Train ─────────────────────────────────────────────────────
t0 = time.time()
vit_history = vit.fit(
    X_train_4d, y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.10,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=6, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=3, factor=0.5, verbose=1)
    ]
)
t1 = time.time()

# ── Evaluate ──────────────────────────────────────────────────
t2 = time.time()
vit_prob = vit.predict(X_test_4d, verbose=0)
t3 = time.time()
vit_pred = np.argmax(vit_prob, axis=1)

evaluate_and_store("ViT-lite", y_test, vit_pred, t1-t0, t3-t2,
                   extra={'history': vit_history.history, 'prob': vit_prob})


# ═════════════════════════════════════════════════════════════
# STEP 7 — SAVE RESULTS SUMMARY TEXT
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 7: Saving results summary...")
print("="*60)

lines = [
    "COMPARATIVE STUDY RESULTS",
    "Dataset : Augmented Digits (14,376 samples | 28x28 | 10 classes)",
    "Split   : 80% Train (11,500) / 20% Test (2,876)",
    "="*72,
    f"{'Model':<16} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
    f"{'F1':>10} {'Train(s)':>10} {'Inf(s)':>8}",
    "-"*72,
]
for name, r in results.items():
    lines.append(
        f"{name:<16} {r['accuracy']*100:>9.2f}% {r['precision']*100:>9.2f}%"
        f" {r['recall']*100:>9.2f}% {r['f1']*100:>9.2f}%"
        f" {r['train_time']:>9.2f}s {r['inf_time']:>7.3f}s"
    )
best_name = max(results, key=lambda k: results[k]['accuracy'])
lines += [
    "="*72,
    f"BEST MODEL: {best_name}  ({results[best_name]['accuracy']*100:.2f}%)",
    "",
    "Per-Class Classification Report — Best Model:",
    classification_report(
        y_test, results[best_name]['y_pred'],
        target_names=[str(i) for i in range(10)]
    )
]
summary_text = "\n".join(lines)
print(summary_text)
with open(OUT + "results_summary.txt", "w") as f:
    f.write(summary_text)
print(f"Saved: results_summary.txt")


# ═════════════════════════════════════════════════════════════
# STEP 8 — GENERATE ALL PLOTS
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 8: Generating all figures...")
print("="*60)

names  = list(results.keys())
colors = ['#2980b9', '#e67e22', '#c0392b', '#8e44ad']
accs   = [results[n]['accuracy'] * 100 for n in names]
y_bin  = label_binarize(y_test, classes=list(range(10)))
pal    = plt.cm.tab10(np.linspace(0, 1, 10))


# ── Figure 1: Accuracy Bar Chart ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(names, accs, color=colors, edgecolor='white', linewidth=1.5, width=0.5)
for b, a in zip(bars, accs):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
            f'{a:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax.set_ylim(70, 108)
ax.set_ylabel('Test Accuracy (%)', fontsize=13)
ax.set_title('Model Accuracy Comparison\n(Augmented Digits — 14,376 Samples, 10 Classes)',
             fontsize=14, fontweight='bold')
ax.axhline(max(accs), color='navy', ls='--', alpha=0.3, lw=1.2)
ax.set_facecolor('#f8f9fa')
ax.grid(axis='y', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "fig1_accuracy.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig1_accuracy.png saved")


# ── Figure 2: All Metrics Grouped Bar ────────────────────────
metric_keys  = ['accuracy', 'precision', 'recall', 'f1']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
metric_colors = ['#2980b9', '#27ae60', '#e67e22', '#8e44ad']
x = np.arange(len(names)); w = 0.18

fig, ax = plt.subplots(figsize=(12, 6))
for i, (mk, ml, mc) in enumerate(zip(metric_keys, metric_labels, metric_colors)):
    vals = [results[n][mk] * 100 for n in names]
    ax.bar(x + i*w, vals, w, label=ml, color=mc, alpha=0.87, edgecolor='white')
ax.set_xticks(x + w * 1.5)
ax.set_xticklabels(names, fontsize=11)
ax.set_ylim(70, 110)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('All Evaluation Metrics — Model Comparison', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_facecolor('#f8f9fa')
ax.grid(axis='y', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "fig2_all_metrics.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig2_all_metrics.png saved")


# ── Figure 3: Confusion Matrices (2x2 grid) ──────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()
cmaps = ['Blues', 'Oranges', 'Reds', 'Purples']
for i, (name, cmap) in enumerate(zip(names, cmaps)):
    cm = results[name]['cm'].astype('float')
    cm_pct = cm / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap=cmap, ax=axes[i],
                xticklabels=range(10), yticklabels=range(10),
                linewidths=0.3, annot_kws={"size": 9})
    axes[i].set_title(
        f'{name}  —  Accuracy: {results[name]["accuracy"]*100:.2f}%',
        fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Predicted Label')
    axes[i].set_ylabel('True Label')
fig.suptitle('Confusion Matrices — All Models (%)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT + "fig3_confusion.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig3_confusion.png saved")


# ── Figure 4: Training Curves (LeNet-5, ResNet-18, ViT) ──────
deep_models = ['LeNet-5', 'ResNet-18', 'ViT-lite']
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for col, name in enumerate(deep_models):
    h  = results[name]['history']
    ep = range(1, len(h['accuracy']) + 1)
    # Accuracy
    axes[0, col].plot(ep, [v*100 for v in h['accuracy']],
                      color='#2980b9', lw=2, label='Train')
    axes[0, col].plot(ep, [v*100 for v in h['val_accuracy']],
                      color='#e74c3c', lw=2, ls='--', label='Validation')
    axes[0, col].set_title(f'{name} — Accuracy', fontsize=12, fontweight='bold')
    axes[0, col].set_xlabel('Epoch')
    axes[0, col].set_ylabel('Accuracy (%)')
    axes[0, col].legend()
    axes[0, col].set_facecolor('#f8f9fa')
    axes[0, col].grid(alpha=0.3)
    # Loss
    axes[1, col].plot(ep, h['loss'],     color='#2980b9', lw=2, label='Train')
    axes[1, col].plot(ep, h['val_loss'], color='#e74c3c', lw=2, ls='--', label='Validation')
    axes[1, col].set_title(f'{name} — Loss', fontsize=12, fontweight='bold')
    axes[1, col].set_xlabel('Epoch')
    axes[1, col].set_ylabel('Loss')
    axes[1, col].legend()
    axes[1, col].set_facecolor('#f8f9fa')
    axes[1, col].grid(alpha=0.3)
fig.suptitle('Training & Validation Curves — Deep Learning Models',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT + "fig4_training_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig4_training_curves.png saved")


# ── Figure 5: ROC Curves — KNN+HOG ───────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
for i in range(10):
    fpr, tpr, _ = roc_curve(y_bin[:, i], results['KNN+HOG']['prob'][:, i])
    ax.plot(fpr, tpr, color=pal[i], lw=1.8,
            label=f'Digit {i} (AUC={auc(fpr, tpr):.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — KNN+HOG\nOne-vs-Rest Strategy',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9, ncol=2)
ax.set_facecolor('#f8f9fa')
ax.grid(alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "fig5_knn_roc.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig5_knn_roc.png saved")


# ── Figure 6: ROC Curves — LeNet-5 ───────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
for i in range(10):
    fpr, tpr, _ = roc_curve(y_bin[:, i], results['LeNet-5']['prob'][:, i])
    ax.plot(fpr, tpr, color=pal[i], lw=1.8,
            label=f'Digit {i} (AUC={auc(fpr, tpr):.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — LeNet-5\nOne-vs-Rest Strategy',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9, ncol=2)
ax.set_facecolor('#f8f9fa')
ax.grid(alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "fig6_lenet_roc.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig6_lenet_roc.png saved")


# ── Figure 7: Per-Class F1 Heatmap ───────────────────────────
f1_matrix = np.zeros((len(names), 10))
for i, name in enumerate(names):
    rep = classification_report(
        y_test, results[name]['y_pred'],
        output_dict=True, zero_division=0)
    for j in range(10):
        f1_matrix[i, j] = rep[str(j)]['f1-score']

fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(f1_matrix * 100, annot=True, fmt='.1f', cmap='YlGn',
            xticklabels=[f'Digit {i}' for i in range(10)],
            yticklabels=names, linewidths=0.5, ax=ax,
            annot_kws={"size": 11})
ax.set_title('Per-Class F1-Score Heatmap — All Models (%)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Digit Class')
ax.set_ylabel('Model')
plt.tight_layout()
plt.savefig(OUT + "fig7_f1_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig7_f1_heatmap.png saved")


# ── Figure 8: Accuracy vs Training Time Scatter ──────────────
fig, ax = plt.subplots(figsize=(9, 6))
for name, color in zip(names, colors):
    ax.scatter(
        results[name]['train_time'],
        results[name]['accuracy'] * 100,
        color=color, s=280, zorder=5,
        edgecolors='white', linewidths=2
    )
    ax.annotate(
        name,
        (results[name]['train_time'], results[name]['accuracy'] * 100),
        textcoords='offset points', xytext=(10, 5),
        fontsize=11, fontweight='bold', color=color
    )
ax.set_xlabel('Training Time (seconds)', fontsize=12)
ax.set_ylabel('Test Accuracy (%)', fontsize=12)
ax.set_title('Accuracy vs Training Time Trade-off',
             fontsize=13, fontweight='bold')
ax.set_facecolor('#f8f9fa')
ax.grid(alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "fig8_tradeoff.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig8_tradeoff.png saved")


# ═════════════════════════════════════════════════════════════
# DONE
# ═════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("ALL EXPERIMENTS COMPLETE!")
print("="*60)
print(f"\nFINAL RESULTS SUMMARY:")
print(f"{'Model':<16} {'Accuracy':>10} {'F1-Score':>10} {'Train Time':>12}")
print("-"*52)
for name, r in results.items():
    print(f"{name:<16} {r['accuracy']*100:>9.2f}% {r['f1']*100:>9.2f}% {r['train_time']:>10.2f}s")
print(f"\nBEST MODEL: {best_name} ({results[best_name]['accuracy']*100:.2f}%)")
print(f"\nAll output files saved to:\n  {OUT}")
print("\nFiles generated:")
files = ['results_summary.txt','fig1_accuracy.png','fig2_all_metrics.png',
         'fig3_confusion.png','fig4_training_curves.png','fig5_knn_roc.png',
         'fig6_lenet_roc.png','fig7_f1_heatmap.png','fig8_tradeoff.png']
for f in files:
    print(f"  ✅ {f}")
