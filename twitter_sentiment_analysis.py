"""
TASK-04: TWITTER SENTIMENT ANALYSIS
====================================

Analyze and visualize sentiment patterns in social media data
to understand public opinion and attitudes towards specific topics or brands.

Dataset: Twitter Sentiment Analysis (Kaggle)
Files needed: twitter_training.csv, twitter_validation.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import warnings
warnings.filterwarnings('ignore')

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

print("="*80)
print("TASK-04: TWITTER SENTIMENT ANALYSIS")
print("="*80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[STEP 1] Loading Twitter datasets...")

# Load training data
try:
    train_df = pd.read_csv('twitter_training.csv', 
                           encoding='latin-1', 
                           header=None,
                           names=['tweet_id', 'entity', 'sentiment', 'text'])
    print(f"✓ Training data loaded: {len(train_df)} tweets")
except FileNotFoundError:
    print("✗ Error: 'twitter_training.csv' not found!")
    print("  Please place the file in the same directory as this script.")
    exit()

# Load validation data
try:
    val_df = pd.read_csv('twitter_validation.csv',
                        encoding='latin-1',
                        header=None, 
                        names=['tweet_id', 'entity', 'sentiment', 'text'])
    print(f"✓ Validation data loaded: {len(val_df)} tweets")
except FileNotFoundError:
    print("⚠ Validation file not found. Using 20% of training data for validation.")
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)

# ============================================================================
# STEP 2: DATA EXPLORATION
# ============================================================================
print("\n[STEP 2] Exploring the data...")

print(f"\nTraining set shape: {train_df.shape}")
print(f"Validation set shape: {val_df.shape}")

print("\nSentiment distribution (Training):")
print(train_df['sentiment'].value_counts())

print("\nSample tweets:")
for i in range(3):
    print(f"\n  Tweet {i+1}: {train_df['text'].iloc[i][:70]}...")
    print(f"  Sentiment: {train_df['sentiment'].iloc[i]}")

# ============================================================================
# STEP 3: TEXT PREPROCESSING
# ============================================================================
print("\n[STEP 3] Preprocessing text data...")

def clean_text(text):
    """Clean tweet text"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)  # Remove mentions
    text = re.sub(r'#', '', text)  # Remove hashtag symbol
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special chars
    text = ' '.join(text.split())  # Remove extra spaces
    return text

train_df['clean_text'] = train_df['text'].apply(clean_text)
val_df['clean_text'] = val_df['text'].apply(clean_text)

# Remove empty texts
train_df = train_df[train_df['clean_text'].str.len() > 0]
val_df = val_df[val_df['clean_text'].str.len() > 0]

print(f"✓ Cleaned {len(train_df)} training tweets")
print(f"✓ Cleaned {len(val_df)} validation tweets")

# ============================================================================
# STEP 4: FEATURE EXTRACTION
# ============================================================================
print("\n[STEP 4] Extracting features (TF-IDF)...")

X_train = train_df['clean_text']
y_train = train_df['sentiment']
X_val = val_df['clean_text']
y_val = val_df['sentiment']

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print(f"✓ Vocabulary size: {len(vectorizer.vocabulary_)}")
print(f"✓ Training features: {X_train_tfidf.shape}")
print(f"✓ Validation features: {X_val_tfidf.shape}")

# ============================================================================
# STEP 5: TRAIN MODEL
# ============================================================================
print("\n[STEP 5] Training sentiment classifier...")

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)
print("✓ Model trained successfully")

# ============================================================================
# STEP 6: EVALUATE MODEL
# ============================================================================
print("\n[STEP 6] Evaluating model on validation set...")

y_pred = model.predict(X_val_tfidf)
accuracy = accuracy_score(y_val, y_pred)

print(f"\n{'='*80}")
print(f"VALIDATION ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*80}")

print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# ============================================================================
# STEP 7: VISUALIZATIONS
# ============================================================================
print("\n[STEP 7] Creating visualizations...")

# 1. Sentiment Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

train_counts = train_df['sentiment'].value_counts()
axes[0].bar(train_counts.index, train_counts.values, color='steelblue', alpha=0.7)
axes[0].set_title('Training Set - Sentiment Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=45)

val_counts = val_df['sentiment'].value_counts()
axes[1].bar(val_counts.index, val_counts.values, color='coral', alpha=0.7)
axes[1].set_title('Validation Set - Sentiment Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Sentiment')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('sentiment_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: sentiment_distribution.png")
plt.close()

# 2. Confusion Matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_val, y_pred)
labels = sorted(y_val.unique())

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix - Validation Set', fontsize=16, fontweight='bold')
plt.ylabel('Actual Sentiment')
plt.xlabel('Predicted Sentiment')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: confusion_matrix.png")
plt.close()

# 3. Top Words by Sentiment
from collections import Counter

sentiments_to_plot = train_df['sentiment'].unique()[:4]
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, sentiment in enumerate(sentiments_to_plot):
    texts = train_df[train_df['sentiment'] == sentiment]['clean_text'].str.cat(sep=' ')
    words = texts.split()
    
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                 'of', 'with', 'is', 'was', 'are', 'be', 'been'}
    words = [w for w in words if w not in stop_words and len(w) > 2]
    
    word_freq = Counter(words).most_common(15)
    if word_freq:
        words_list, counts = zip(*word_freq)
        
        axes[idx].barh(range(len(words_list)), counts, color='teal', alpha=0.7)
        axes[idx].set_yticks(range(len(words_list)))
        axes[idx].set_yticklabels(words_list)
        axes[idx].set_xlabel('Frequency')
        axes[idx].set_title(f'{sentiment} - Top 15 Words', fontsize=12, fontweight='bold')
        axes[idx].invert_yaxis()

plt.tight_layout()
plt.savefig('top_words_by_sentiment.png', dpi=300, bbox_inches='tight')
print("✓ Saved: top_words_by_sentiment.png")
plt.close()

# 4. Sentiment Pie Chart
plt.figure(figsize=(10, 8))
sentiment_pct = train_df['sentiment'].value_counts()
colors = plt.cm.Set3(range(len(sentiment_pct)))

plt.pie(sentiment_pct.values, labels=sentiment_pct.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontsize': 12})
plt.title('Overall Sentiment Distribution', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('sentiment_pie_chart.png', dpi=300, bbox_inches='tight')
print("✓ Saved: sentiment_pie_chart.png")
plt.close()

# 5. Model Performance Bar Chart
plt.figure(figsize=(8, 6))
sentiments = sorted(y_val.unique())
accuracies = []

for sent in sentiments:
    mask = y_val == sent
    if mask.sum() > 0:
        acc = accuracy_score(y_val[mask], y_pred[mask])
        accuracies.append(acc * 100)
    else:
        accuracies.append(0)

plt.bar(sentiments, accuracies, color='skyblue', alpha=0.7, edgecolor='black')
plt.axhline(y=accuracy*100, color='red', linestyle='--', label=f'Overall: {accuracy*100:.1f}%')
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Model Accuracy by Sentiment Class', fontsize=14, fontweight='bold')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('accuracy_by_sentiment.png', dpi=300, bbox_inches='tight')
print("✓ Saved: accuracy_by_sentiment.png")
plt.close()

# ============================================================================
# STEP 8: SAVE RESULTS
# ============================================================================
print("\n[STEP 8] Saving results...")

# Save predictions
results_df = pd.DataFrame({
    'text': val_df['text'].values,
    'actual': y_val.values,
    'predicted': y_pred,
    'correct': y_val.values == y_pred
})
results_df.to_csv('predictions.csv', index=False)
print("✓ Saved: predictions.csv")

# Save summary statistics
with open('analysis_summary.txt', 'w', encoding='utf-8') as f:
    f.write("TWITTER SENTIMENT ANALYSIS - SUMMARY REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("DATASET STATISTICS:\n")
    f.write(f"  Training samples: {len(train_df)}\n")
    f.write(f"  Validation samples: {len(val_df)}\n")
    f.write(f"  Total tweets analyzed: {len(train_df) + len(val_df)}\n\n")
    
    f.write("SENTIMENT DISTRIBUTION (Training):\n")
    for sent, count in train_df['sentiment'].value_counts().items():
        pct = (count / len(train_df)) * 100
        f.write(f"  {sent}: {count} ({pct:.1f}%)\n")
    
    f.write(f"\nMODEL PERFORMANCE:\n")
    f.write(f"  Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
    
    f.write("CLASSIFICATION REPORT:\n")
    f.write(classification_report(y_val, y_pred))
    
    f.write("\n" + "="*80 + "\n")
    f.write("FILES GENERATED:\n")
    f.write("  1. sentiment_distribution.png\n")
    f.write("  2. confusion_matrix.png\n")
    f.write("  3. top_words_by_sentiment.png\n")
    f.write("  4. sentiment_pie_chart.png\n")
    f.write("  5. accuracy_by_sentiment.png\n")
    f.write("  6. predictions.csv\n")
    f.write("  7. analysis_summary.txt\n")

print("✓ Saved: analysis_summary.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE!")
print("="*80)

print(f"""
SUMMARY:
  • Analyzed {len(train_df) + len(val_df):,} tweets
  • Model Accuracy: {accuracy*100:.2f}%
  • Generated 7 output files

OUTPUT FILES:
  📊 sentiment_distribution.png    - Sentiment breakdown
  📊 confusion_matrix.png          - Prediction accuracy matrix
  📊 top_words_by_sentiment.png    - Most common words per sentiment
  📊 sentiment_pie_chart.png       - Overall sentiment proportions
  📊 accuracy_by_sentiment.png     - Performance by class
  📄 predictions.csv               - All predictions
  📄 analysis_summary.txt          - Detailed report

Next Steps:
  1. Review the visualizations
  2. Check predictions.csv for detailed results
  3. Read analysis_summary.txt for complete report
""")

print("="*80)
