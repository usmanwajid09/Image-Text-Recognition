"""
============================================================
PROJECT 4: Image or Text Recognition (Basic)
DecodeLabs Industrial Training Kit | Batch 2026
============================================================
Goal      : Implement basic image AND text recognition tasks
            using pre-trained models / available libraries
Approach  : 
  Part A – IMAGE Recognition: CNN on MNIST (handwritten digits)
            using scikit-learn's built-in digit dataset (no download needed)
  Part B – TEXT Recognition : Named Entity Recognition (NER)
            + Text Classification using rule-based + ML pipeline
Key Skills: Using AI libraries, understanding model outputs
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report, f1_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import re
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  PROJECT 4 – IMAGE & TEXT RECOGNITION (BASIC)")
print("=" * 60)

# ═══════════════════════════════════════════════════════
# PART A – IMAGE RECOGNITION
# Recognising handwritten digits (8x8 pixel images)
# Dataset: sklearn digits (similar structure to MNIST)
# ═══════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  PART A — IMAGE RECOGNITION (Handwritten Digits)")
print("─"*50)

digits = load_digits()
X_img  = digits.images     # shape: (1797, 8, 8)
X_flat = digits.data       # shape: (1797, 64) — flattened pixels
y_img  = digits.target     # labels: 0-9

print(f"\n[INFO] Total images     : {len(X_img)}")
print(f"[INFO] Image shape      : {X_img[0].shape}  (8×8 pixels)")
print(f"[INFO] Pixel range      : {X_flat.min():.0f} – {X_flat.max():.0f}")
print(f"[INFO] Classes          : {list(range(10))}")
print(f"[INFO] Samples per class: {np.bincount(y_img).tolist()}")

# ─── EDA: Visualise Sample Digits ───────────────────────
fig, axes = plt.subplots(2, 10, figsize=(20, 5))
fig.suptitle("Project 4 – Part A: Handwritten Digit Samples (0–9)", fontsize=14, fontweight='bold')
for digit in range(10):
    idx = np.where(y_img == digit)[0][0]
    axes[0, digit].imshow(X_img[idx], cmap='gray_r', interpolation='nearest')
    axes[0, digit].set_title(f"Label: {digit}", fontsize=9)
    axes[0, digit].axis('off')
    # Second row: a different sample
    idx2 = np.where(y_img == digit)[0][3]
    axes[1, digit].imshow(X_img[idx2], cmap='Blues', interpolation='nearest')
    axes[1, digit].axis('off')
plt.tight_layout()
plt.savefig("/home/claude/project4_digit_samples.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] Digit samples saved → project4_digit_samples.png")

# ─── Model Training ─────────────────────────────────────
X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_flat, y_img, test_size=0.2, random_state=42, stratify=y_img)

scaler_img   = StandardScaler()
X_train_is   = scaler_img.fit_transform(X_train_i)
X_test_is    = scaler_img.transform(X_test_i)

# Three models compared
img_models = {
    "KNN (k=5)"         : KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF Kernel)"  : SVC(kernel='rbf', C=5, gamma=0.01, random_state=42),
    "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                         random_state=42, learning_rate_init=0.001),
}

img_results = {}
for name, model in img_models.items():
    model.fit(X_train_is, y_train_i)
    preds = model.predict(X_test_is)
    img_results[name] = {
        "model"    : model,
        "preds"    : preds,
        "accuracy" : accuracy_score(y_test_i, preds),
        "f1"       : f1_score(y_test_i, preds, average='weighted'),
    }
    print(f"\n  ── {name} ──")
    print(f"  Accuracy  : {img_results[name]['accuracy']:.4f}")
    print(f"  F1-Score  : {img_results[name]['f1']:.4f}")

best_img_model_name = max(img_results, key=lambda k: img_results[k]['f1'])
best_img_model      = img_results[best_img_model_name]['model']
best_img_preds      = img_results[best_img_model_name]['preds']
print(f"\n[INFO] Best model: {best_img_model_name} (F1={img_results[best_img_model_name]['f1']:.4f})")

# ─── Visualise: Correct + Wrong Predictions ─────────────
correct_mask = best_img_preds == y_test_i
wrong_mask   = ~correct_mask
wrong_indices = np.where(wrong_mask)[0]

fig, axes = plt.subplots(2, 8, figsize=(20, 6))
fig.suptitle(f"Project 4 – Part A: Predictions [{best_img_model_name}]",
             fontsize=14, fontweight='bold')
# Correct predictions
correct_indices = np.where(correct_mask)[0][:8]
for i, idx in enumerate(correct_indices):
    img = X_test_i[idx].reshape(8, 8)
    axes[0, i].imshow(img, cmap='Greens', interpolation='nearest')
    axes[0, i].set_title(f"T:{y_test_i[idx]} P:{best_img_preds[idx]}", fontsize=8, color='green')
    axes[0, i].axis('off')
# Wrong predictions
for i in range(8):
    if i < len(wrong_indices):
        idx = wrong_indices[i]
        img = X_test_i[idx].reshape(8, 8)
        axes[1, i].imshow(img, cmap='Reds', interpolation='nearest')
        axes[1, i].set_title(f"T:{y_test_i[idx]} P:{best_img_preds[idx]}", fontsize=8, color='red')
    axes[1, i].axis('off')
axes[0, 0].set_ylabel("✓ Correct", fontsize=9, color='green')
axes[1, 0].set_ylabel("✗ Wrong",   fontsize=9, color='red')
plt.tight_layout()
plt.savefig("/home/claude/project4_predictions.png", dpi=150, bbox_inches='tight')
plt.close()
print("[INFO] Predictions saved → project4_predictions.png")

# ═══════════════════════════════════════════════════════
# PART B – TEXT RECOGNITION
# Named Entity Recognition (rule-based) + 
# Text Classification (ML-based sentiment)
# ═══════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  PART B — TEXT RECOGNITION (NER + Classification)")
print("─"*50)

# ─── B1: Named Entity Recognition (Rule-Based) ──────────
print("\n[B1] Named Entity Recognition (NER)")

NER_PATTERNS = {
    "PERSON"       : r'\b(Mr\.|Mrs\.|Dr\.|Prof\.)?\s?[A-Z][a-z]+\s[A-Z][a-z]+\b',
    "EMAIL"        : r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "PHONE"        : r'\b(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
    "URL"          : r'https?://[^\s]+',
    "DATE"         : r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s\d{1,2},?\s\d{4}\b',
    "MONEY"        : r'\$\d+(?:,\d{3})*(?:\.\d{2})?',
    "TECH_TERM"    : r'\b(Python|TensorFlow|PyTorch|JavaScript|React|Docker|Kubernetes|AWS|SQL|Linux|Git)\b',
    "ORGANIZATION" : r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s(?:Inc|Ltd|Corp|LLC|University|Institute|Labs|AI)\b',
}

def extract_entities(text: str) -> dict:
    """Extract named entities from text using regex patterns."""
    entities = {}
    for entity_type, pattern in NER_PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            entities[entity_type] = list(set([m if isinstance(m, str) else m[0] for m in matches]))
    return entities

# Sample texts for NER
sample_texts = [
    "Dr. Sarah Johnson from DecodeLabs AI developed a Python and TensorFlow model. Contact: sarah@decodelabs.tech or +1-555-123-4567",
    "Mr. Ali Hassan joined Amazon AWS on January 15, 2024. The project budget was $50,000. Visit https://www.decodelabs.tech for details.",
    "React and Docker are used by Google Inc and Microsoft Corp. The system was deployed on 12/25/2023 with Kubernetes.",
]

print("\n  Sample NER Results:")
for i, text in enumerate(sample_texts, 1):
    entities = extract_entities(text)
    print(f"\n  Text {i}: {text[:80]}...")
    for ent_type, values in entities.items():
        print(f"    [{ent_type}]: {values}")

# ─── B2: Text Classification (Sentiment + Category) ─────
print("\n[B2] Text Classification (Multi-label)")

# Training data: tech news / reviews (synthetic but realistic)
train_texts = [
    # Positive
    "This machine learning framework is absolutely incredible and works perfectly",
    "Excellent AI tool, very satisfied with the model performance and accuracy",
    "Outstanding deep learning results, exceeded all expectations completely",
    "Python is a fantastic programming language for data science projects",
    "The neural network achieved superb accuracy on the test dataset",
    "Amazing cloud infrastructure, the deployment was seamless and fast",
    "Brilliant algorithm, highly recommend for all classification tasks",
    # Negative
    "This model performs terribly and produces completely wrong predictions",
    "Awful library, the documentation is missing and it crashes constantly",
    "Terrible performance, the training takes forever and results are poor",
    "Worst framework I have used, broken APIs and zero support available",
    "Horrible experience with this tool, complete waste of time and money",
    "Failed to install, broken dependencies and no helpful error messages",
    "The model is completely useless and does not work as described at all",
    # Neutral
    "The model achieves average performance on standard benchmark datasets",
    "The library is functional and meets basic requirements nothing special",
    "Acceptable results for the price, works but could be much better",
    "Standard performance expected for this type of algorithm overall",
    "Mediocre implementation, does what it says but nothing more really",
    "The tool is adequate for simple tasks but lacks advanced features",
]
train_labels = (["positive"] * 7 + ["negative"] * 7 + ["neutral"] * 6)

test_texts = [
    "Excellent Python library, the model accuracy is outstanding",
    "This framework crashes and wastes everyone's time completely",
    "Average performance as expected from standard algorithms",
    "TensorFlow makes deep learning much easier and more accessible",
    "Terrible documentation and broken installation scripts here",
    "The results are decent enough for basic use cases I suppose",
]
test_labels = ["positive", "negative", "neutral", "positive", "negative", "neutral"]

# ML Pipeline: TF-IDF + Logistic Regression
text_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=1)),
    ('clf',   LogisticRegression(max_iter=500, C=2, random_state=42)),
])
text_pipeline.fit(train_texts, train_labels)

test_predictions  = text_pipeline.predict(test_texts)
test_probabilities = text_pipeline.predict_proba(test_texts)

print("\n  Text Classification Results:")
label_order = text_pipeline.classes_
for i, (text, true_label, pred_label, proba) in enumerate(
        zip(test_texts, test_labels, test_predictions, test_probabilities), 1):
    confidence = max(proba)
    correct_mark = "✓" if pred_label == true_label else "✗"
    print(f"\n  Text {i}: {text[:60]}...")
    print(f"    True: {true_label:10s} | Predicted: {pred_label:10s} | "
          f"Confidence: {confidence*100:.1f}% {correct_mark}")

text_acc = accuracy_score(test_labels, test_predictions)
text_f1  = f1_score(test_labels, test_predictions, average='weighted')
print(f"\n  Classification Accuracy : {text_acc:.4f}")
print(f"  Classification F1-Score : {text_f1:.4f}")

# ═══════════════════════════════════════════════════════
# FINAL RESULTS VISUALISATION
# ═══════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 10))
fig.suptitle("Project 4 – Image & Text Recognition Results", fontsize=16, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

# (a) Digit recognition accuracy comparison
ax1 = fig.add_subplot(gs[0, 0])
model_names = list(img_results.keys())
accuracies  = [img_results[m]['accuracy'] * 100 for m in model_names]
f1_scores   = [img_results[m]['f1'] * 100 for m in model_names]
x = np.arange(len(model_names))
bars1 = ax1.bar(x - 0.2, accuracies, 0.35, label='Accuracy', color='#2980b9', edgecolor='white')
bars2 = ax1.bar(x + 0.2, f1_scores,  0.35, label='F1-Score',  color='#27ae60', edgecolor='white')
ax1.set_title("Image Recognition\nModel Comparison")
ax1.set_xticks(x)
ax1.set_xticklabels([m.split('(')[0].strip() for m in model_names], fontsize=8)
ax1.set_ylabel("Score (%)")
ax1.set_ylim(85, 102)
ax1.legend(fontsize=8)
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f'{bar.get_height():.1f}', ha='center', fontsize=7)

# (b) Best model confusion matrix
ax2 = fig.add_subplot(gs[0, 1])
cm_img = confusion_matrix(y_test_i, best_img_preds)
sns.heatmap(cm_img, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=range(10), yticklabels=range(10), linewidths=0.3,
            annot_kws={"size": 8})
ax2.set_title(f"Confusion Matrix\n{best_img_model_name}")
ax2.set_ylabel("True Digit")
ax2.set_xlabel("Predicted Digit")

# (c) Per-digit accuracy
ax3 = fig.add_subplot(gs[0, 2])
per_digit_acc = []
for digit in range(10):
    mask = y_test_i == digit
    per_digit_acc.append(accuracy_score(y_test_i[mask], best_img_preds[mask]) * 100)
ax3.bar(range(10), per_digit_acc, color=[plt.cm.RdYlGn(v/100) for v in per_digit_acc],
        edgecolor='white')
ax3.set_title("Per-Digit Recognition Accuracy")
ax3.set_xlabel("Digit")
ax3.set_ylabel("Accuracy (%)")
ax3.set_xticks(range(10))
ax3.set_ylim(85, 102)
for i, v in enumerate(per_digit_acc):
    ax3.text(i, v + 0.3, f'{v:.0f}%', ha='center', fontsize=8)

# (d) Text classification confidence chart
ax4 = fig.add_subplot(gs[1, 0])
short_labels = [f"Text {i+1}" for i in range(len(test_texts))]
proba_matrix = text_pipeline.predict_proba(test_texts)
label_order  = list(text_pipeline.classes_)
colors_text  = ['#e74c3c', '#f39c12', '#27ae60']  # neg, neu, pos or alphabetical
bottom = np.zeros(len(test_texts))
for j, label in enumerate(label_order):
    ax4.bar(short_labels, proba_matrix[:, j], bottom=bottom,
            label=label.capitalize(), color=colors_text[j % 3], edgecolor='white')
    bottom += proba_matrix[:, j]
ax4.set_title("Text Classification\nConfidence Distribution")
ax4.set_ylabel("Probability")
ax4.legend(fontsize=8)
ax4.set_xticklabels(short_labels, rotation=15, fontsize=8)

# (e) NER entity type frequency across all texts
ax5 = fig.add_subplot(gs[1, 1])
entity_counts = {}
for text in sample_texts:
    entities = extract_entities(text)
    for ent_type in entities:
        entity_counts[ent_type] = entity_counts.get(ent_type, 0) + len(entities[ent_type])
if entity_counts:
    types  = list(entity_counts.keys())
    counts = list(entity_counts.values())
    ax5.barh(types, counts, color='#8e44ad', edgecolor='white')
    ax5.set_title("NER Entity Frequency\nAcross Sample Texts")
    ax5.set_xlabel("Count")

# (f) Summary metrics table
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
best_acc = img_results[best_img_model_name]['accuracy']
best_f1  = img_results[best_img_model_name]['f1']
table_data = [
    ["Task",                   "Metric",   "Score"],
    ["Image Recognition\n(Best: "+best_img_model_name.split('(')[0]+")", "Accuracy", f"{best_acc*100:.1f}%"],
    ["Image Recognition",      "F1-Score", f"{best_f1*100:.1f}%"],
    ["Text Classification",    "Accuracy", f"{text_acc*100:.1f}%"],
    ["Text Classification",    "F1-Score", f"{text_f1*100:.1f}%"],
    ["NER",                    "Entities", f"{sum(entity_counts.values())} found"],
]
table = ax6.table(cellText=table_data[1:], colLabels=table_data[0],
                   loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.8)
for j in range(3):
    table[0, j].set_facecolor('#2c3e50')
    table[0, j].set_text_props(color='white', fontweight='bold')
ax6.set_title("Summary Results", fontsize=12, fontweight='bold', pad=20)

plt.savefig("/home/claude/project4_results.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[INFO] Final results saved → project4_results.png")
print(f"\n{'='*50}")
print(f"  FINAL SUMMARY")
print(f"{'='*50}")
print(f"  Image Recognition (Best) — Accuracy: {best_acc*100:.1f}%  F1: {best_f1*100:.1f}%")
print(f"  Text Classification      — Accuracy: {text_acc*100:.1f}%  F1: {text_f1*100:.1f}%")
print(f"  NER Entities Detected    — {sum(entity_counts.values())} entities across 3 texts")
print(f"\n[DONE] Project 4 complete.\n")
