"""
Amazon Review Sentiment Analysis Pipeline
==========================================
This script performs end-to-end sentiment analysis on Amazon cell phone reviews.
It includes data cleaning, exploration, model training, and evaluation.
"""

import json
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# SECTION 1: DATA LOADING
# ============================================================================

def load_json_data(filepath):
    """
    Load JSON Lines formatted data from file.
    
    Args:
        filepath (str): Path to the JSON lines file
        
    Returns:
        pd.DataFrame: Loaded data as a DataFrame
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    
    df = pd.DataFrame(data)
    print(f"[OK] Loaded {len(df)} reviews")
    return df


# ============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

def explore_data(df):
    """
    Perform initial exploratory data analysis on the dataset.
    
    Args:
        df (pd.DataFrame): The dataset to explore
    """
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    # Basic info
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Names and Types:")
    print(df.dtypes)
    
    # Check for missing values
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    
    # Rating distribution
    print(f"\nRating Distribution:")
    print(df['overall'].value_counts().sort_index())
    
    # Text statistics
    df['review_length'] = df['reviewText'].str.len()
    df['word_count'] = df['reviewText'].str.split().str.len()
    
    print(f"\nReview Text Statistics:")
    print(f"  Average length: {df['review_length'].mean():.0f} characters")
    print(f"  Average words: {df['word_count'].mean():.0f} words")
    print(f"  Min words: {df['word_count'].min()}")
    print(f"  Max words: {df['word_count'].max()}")
    
    return df


# ============================================================================
# SECTION 3: DATA CLEANING
# ============================================================================

def clean_text(text):
    """
    Clean text by removing special characters, URLs, and normalizing.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and digits, keep only letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_data(df):
    """
    Clean and preprocess the dataset.
    
    Args:
        df (pd.DataFrame): Raw dataset
        
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    print("\n" + "="*70)
    print("DATA CLEANING & PREPROCESSING")
    print("="*70)
    
    df = df.copy()
    
    # Remove rows with missing critical columns
    required_columns = ['reviewText', 'overall']
    df = df.dropna(subset=required_columns)
    print(f"\n[OK] Removed rows with missing values: {len(df)} rows remaining")
    
    # Remove duplicate reviews (same reviewer, same text)
    df = df.drop_duplicates(subset=['reviewerID', 'reviewText'], keep='first')
    print(f"[OK] Removed duplicates: {len(df)} rows remaining")
    
    # Clean review text
    df['reviewText_cleaned'] = df['reviewText'].apply(clean_text)
    
    # Remove reviews that became empty after cleaning
    df = df[df['reviewText_cleaned'].str.len() > 0]
    print(f"[OK] Removed empty reviews after cleaning: {len(df)} rows remaining")
    
    # Remove very short reviews (less than 5 words)
    df['word_count'] = df['reviewText_cleaned'].str.split().str.len()
    df = df[df['word_count'] >= 5]
    print(f"[OK] Removed very short reviews (<5 words): {len(df)} rows remaining")
    
    print(f"\n[OK] Data cleaning complete!")
    
    return df


# ============================================================================
# SECTION 4: FEATURE ENGINEERING & SENTIMENT LABELING
# ============================================================================

def create_sentiment_labels(df):
    """
    Convert rating scores to sentiment labels.
    1-2 stars: Negative
    3 stars: Neutral
    4-5 stars: Positive
    
    Args:
        df (pd.DataFrame): Dataset with 'overall' column
        
    Returns:
        pd.DataFrame: Dataset with 'sentiment' column
    """
    def rate_to_sentiment(rating):
        if rating <= 2:
            return 'Negative'
        elif rating == 3:
            return 'Neutral'
        else:
            return 'Positive'
    
    df['sentiment'] = df['overall'].apply(rate_to_sentiment)
    
    print(f"\nSentiment Distribution:")
    print(df['sentiment'].value_counts())
    
    return df


# ============================================================================
# SECTION 5: DATA SPLITTING
# ============================================================================

def split_data(df, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Args:
        df (pd.DataFrame): Cleaned dataset
        test_size (float): Proportion of test set
        random_state (int): Random seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print("\n" + "="*70)
    print("DATA SPLITTING")
    print("="*70)
    
    X = df['reviewText_cleaned']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train)} ({100*(1-test_size):.0f}%)")
    print(f"Testing set size: {len(X_test)} ({100*test_size:.0f}%)")
    
    return X_train, X_test, y_train, y_test


# ============================================================================
# SECTION 6: FEATURE EXTRACTION (VECTORIZATION)
# ============================================================================

def vectorize_text(X_train, X_test, max_features=5000):
    """
    Convert text to TF-IDF feature vectors.
    
    Args:
        X_train (pd.Series): Training text data
        X_test (pd.Series): Testing text data
        max_features (int): Maximum number of features
        
    Returns:
        tuple: (X_train_vec, X_test_vec, vectorizer)
    """
    print("\n" + "="*70)
    print("FEATURE EXTRACTION (TF-IDF VECTORIZATION)")
    print("="*70)
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # Use unigrams and bigrams
        min_df=5,            # Minimum document frequency
        max_df=0.8,          # Maximum document frequency
        stop_words='english'
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"\n[OK] Vectorization complete!")
    print(f"  Feature matrix shape: {X_train_vec.shape}")
    print(f"  Number of features: {X_train_vec.shape[1]}")
    
    return X_train_vec, X_test_vec, vectorizer


# ============================================================================
# SECTION 7: MODEL TRAINING
# ============================================================================

def train_models(X_train, X_test, y_train, y_test):
    """
    Train multiple sentiment classification models.
    
    Args:
        X_train: Training features (vectorized text)
        X_test: Testing features (vectorized text)
        y_train: Training labels
        y_test: Testing labels
        
    Returns:
        dict: Trained models and their results
    """
    print("\n" + "="*70)
    print("MODEL TRAINING")
    print("="*70)
    
    results = {}
    
    # Model 1: Logistic Regression
    print("\n[1] Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=200, random_state=42, n_jobs=-1)
    lr_model.fit(X_train, y_train)
    
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    
    results['Logistic Regression'] = {
        'model': lr_model,
        'predictions': lr_pred,
        'accuracy': lr_acc
    }
    print(f"    Accuracy: {lr_acc:.4f}")
    
    # Model 2: Random Forest
    print("\n[2] Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=20, 
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    
    results['Random Forest'] = {
        'model': rf_model,
        'predictions': rf_pred,
        'accuracy': rf_acc
    }
    print(f"    Accuracy: {rf_acc:.4f}")
    
    return results


# ============================================================================
# SECTION 8: MODEL EVALUATION
# ============================================================================

def evaluate_models(results, y_test):
    """
    Evaluate and compare all trained models.
    
    Args:
        results (dict): Dictionary containing trained models and predictions
        y_test: Test labels
    """
    print("\n" + "="*70)
    print("MODEL EVALUATION & COMPARISON")
    print("="*70)
    
    for model_name, model_data in results.items():
        print(f"\n{'='*70}")
        print(f"Model: {model_name}")
        print(f"{'='*70}")
        
        predictions = model_data['predictions']
        accuracy = model_data['accuracy']
        
        print(f"\nOverall Accuracy: {accuracy:.4f}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, predictions))
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, predictions)
        print(cm)


# ============================================================================
# SECTION 9: PREDICTION ON NEW REVIEWS
# ============================================================================

def predict_sentiment(text, model, vectorizer):
    """
    Predict sentiment for a new review text.
    
    Args:
        text (str): Review text to analyze
        model: Trained sentiment model
        vectorizer: TF-IDF vectorizer
        
    Returns:
        str: Predicted sentiment (Positive, Neutral, or Negative)
    """
    # Clean the text
    cleaned_text = clean_text(text)
    
    # Vectorize
    text_vec = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    
    return prediction


# ============================================================================
# SECTION 10: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function for the sentiment analysis pipeline."""
    
    print("\n" + "="*70)
    print("AMAZON REVIEW SENTIMENT ANALYSIS PIPELINE")
    print("="*70)
    
    # Step 1: Load data
    print("\n[STEP 1] Loading data...")
    # Use the full path to the JSON file
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_file = os.path.join(script_dir, 'Cell_Phones_and_Accessories_5.json')
    df = load_json_data(json_file)
    
    # Step 2: Exploratory analysis
    print("\n[STEP 2] Exploratory data analysis...")
    df = explore_data(df)
    
    # Step 3: Clean and preprocess
    print("\n[STEP 3] Data cleaning and preprocessing...")
    df = preprocess_data(df)
    
    # Step 4: Create sentiment labels
    print("\n[STEP 4] Creating sentiment labels...")
    df = create_sentiment_labels(df)
    
    # Step 5: Split data
    print("\n[STEP 5] Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df)
    
    # Step 6: Vectorize text
    print("\n[STEP 6] Vectorizing text...")
    X_train_vec, X_test_vec, vectorizer = vectorize_text(X_train, X_test)
    
    # Step 7: Train models
    print("\n[STEP 7] Training models...")
    results = train_models(X_train_vec, X_test_vec, y_train, y_test)
    
    # Step 8: Evaluate models
    print("\n[STEP 8] Evaluating models...")
    evaluate_models(results, y_test)
    
    # Step 9: Test on sample reviews
    print("\n" + "="*70)
    print("TESTING ON SAMPLE REVIEWS")
    print("="*70)
    
    best_model = results['Logistic Regression']['model']
    
    sample_reviews = [
        "This product is amazing! I love it so much. Great quality and fast delivery.",
        "It's okay, not great but not bad either. Works as expected.",
        "Terrible product. It broke after one day. Complete waste of money. Do not buy!"
    ]
    
    print("\nSample Review Analysis:")
    for i, review in enumerate(sample_reviews, 1):
        sentiment = predict_sentiment(review, best_model, vectorizer)
        print(f"\n[Review {i}]")
        print(f"Text: {review}")
        print(f"Sentiment: {sentiment}")
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
