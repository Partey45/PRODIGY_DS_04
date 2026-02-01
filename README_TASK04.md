# Task-04: Twitter Sentiment Analysis

## 📋 Overview
Analyze and visualize sentiment patterns in social media data to understand public opinion and attitudes towards specific topics or brands.

## 📁 Required Files

Place these files in the same folder as the Python script:

1. **twitter_training.csv** - Training dataset
2. **twitter_validation.csv** - Validation dataset

Download from: https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%2004

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Step 2: Place Dataset Files
Put `twitter_training.csv` and `twitter_validation.csv` in the same folder as `twitter_sentiment_analysis.py`

### Step 3: Run the Script
```bash
python twitter_sentiment_analysis.py
```

## 📊 What It Does

The script will:
1. ✅ Load both training and validation datasets
2. ✅ Clean and preprocess tweet text
3. ✅ Extract features using TF-IDF
4. ✅ Train a sentiment classification model
5. ✅ Evaluate on validation data
6. ✅ Generate 5 visualizations
7. ✅ Save predictions and summary report

## 🎯 Output Files

After running, you'll get:

### Visualizations (PNG images):
1. **sentiment_distribution.png** - Bar charts showing sentiment counts
2. **confusion_matrix.png** - Model prediction accuracy heatmap
3. **top_words_by_sentiment.png** - Most frequent words per sentiment
4. **sentiment_pie_chart.png** - Pie chart of sentiment proportions
5. **accuracy_by_sentiment.png** - Performance breakdown by class

### Data Files:
6. **predictions.csv** - All predictions with actual vs predicted labels
7. **analysis_summary.txt** - Complete text report

## 📈 Expected Results

- **Accuracy**: 75-85% (typical for sentiment analysis)
- **Dataset Size**: 74,000+ tweets (training + validation)
- **Sentiments**: Positive, Negative, Neutral, Irrelevant

## 🔧 Troubleshooting

### "File not found" error:
Make sure CSV files are in the same directory as the script.
```bash
# Check files in directory (Windows)
dir

# Check files in directory (Mac/Linux)
ls
```

### "Module not found" error:
Install the required library:
```bash
pip install library-name
```

### No visualizations appearing:
Check your current folder - PNG files should be saved there.

## 💡 Understanding the Output

### Confusion Matrix
Shows where the model makes mistakes:
- Diagonal = Correct predictions ✓
- Off-diagonal = Incorrect predictions ✗

### Top Words
Words that appear most frequently in each sentiment category.
Helps understand what people talk about in positive/negative/neutral tweets.

### Accuracy by Sentiment
Some sentiments are easier to detect than others.
This chart shows which ones the model performs best on.

## 📚 What You'll Learn

- Text preprocessing techniques
- TF-IDF feature extraction
- Classification with Logistic Regression
- Model evaluation metrics
- Data visualization
- Train/validation split methodology

## 🎓 Next Steps

After running the analysis:
1. Review the visualizations
2. Examine predictions.csv to see specific examples
3. Read analysis_summary.txt for detailed metrics
4. Try improving accuracy by:
   - Adding more features
   - Trying different models
   - Adjusting preprocessing steps

---

**Task**: Sentiment Analysis  
**Dataset**: Twitter Sentiment (Kaggle)  
**Goal**: Understand public opinion through social media analysis
