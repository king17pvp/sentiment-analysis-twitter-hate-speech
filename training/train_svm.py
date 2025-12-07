"""
SVM Training Script for Hate Speech Detection
Uses TF-IDF features combined with count features for 3-class classification
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import pickle
from datetime import datetime

# Add parent directory to path to import preprocessing module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import preprocess, get_preprocessing_config
from utils.eval import (
    evaluate_model,
    plot_confusion_matrix,
    print_class_distribution,
    save_results_summary
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train SVM model for hate speech detection'
    )
    
    # Data arguments
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/train.csv',
        help='Path to training data CSV file'
    )
    parser.add_argument(
        '--text_column',
        type=str,
        default='tweet',
        help='Name of column containing text data'
    )
    parser.add_argument(
        '--label_column',
        type=str,
        default='class',
        help='Name of column containing labels'
    )
    parser.add_argument(
        '--test_size',
        type=float,
        default=0.2,
        help='Proportion of data to use for testing (default: 0.2)'
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random state for reproducibility (default: 42)'
    )
    
    # TF-IDF arguments
    parser.add_argument(
        '--max_features',
        type=int,
        default=5000,
        help='Maximum number of TF-IDF features (default: 5000)'
    )
    parser.add_argument(
        '--ngram_range',
        type=str,
        default='1,2',
        help='N-gram range for TF-IDF (format: min,max, default: 1,2)'
    )
    parser.add_argument(
        '--min_df',
        type=int,
        default=2,
        help='Minimum document frequency for TF-IDF (default: 2)'
    )
    parser.add_argument(
        '--max_df',
        type=float,
        default=0.9,
        help='Maximum document frequency for TF-IDF (default: 0.9)'
    )
    
    # SVM hyperparameters
    parser.add_argument(
        '--kernel',
        type=str,
        default='rbf',
        choices=['linear', 'poly', 'rbf', 'sigmoid'],
        help='SVM kernel type (default: rbf)'
    )
    parser.add_argument(
        '--C',
        type=float,
        default=1.0,
        help='Regularization parameter C (default: 1.0)'
    )
    parser.add_argument(
        '--gamma',
        type=str,
        default='scale',
        help='Kernel coefficient gamma (default: scale, options: scale, auto, or float)'
    )
    parser.add_argument(
        '--degree',
        type=int,
        default=3,
        help='Degree for polynomial kernel (default: 3)'
    )
    parser.add_argument(
        '--class_weight',
        type=str,
        default=None,
        help='Class weights (None or "balanced", default: None)'
    )
    
    # Feature arguments
    parser.add_argument(
        '--use_count_features',
        action='store_true',
        default=True,
        help='Use count features (hate_speech_count, offensive_language_count, neither_count)'
    )
    parser.add_argument(
        '--scale_features',
        action='store_true',
        default=True,
        help='Scale numerical features using StandardScaler'
    )
    
    # Output arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='models/svm',
        help='Directory to save trained model and results (default: models/svm)'
    )
    parser.add_argument(
        '--save_plots',
        action='store_true',
        default=True,
        help='Save confusion matrix and other plots'
    )
    
    # Preprocessing arguments
    parser.add_argument(
        '--no_stemming',
        action='store_true',
        help='Disable stemming in preprocessing'
    )
    parser.add_argument(
        '--no_stopwords',
        action='store_true',
        help='Keep stopwords in preprocessing'
    )
    
    return parser.parse_args()


def load_data(data_path):
    """Load the dataset."""
    print(f"\n{'='*80}")
    print(f"Loading data from: {data_path}")
    print(f"{'='*80}\n")
    
    df = pd.read_csv(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nClass distribution:")
    print(df['class'].value_counts().sort_index())
    print(f"\nNull values:")
    print(df.isnull().sum())
    
    return df


def preprocess_data(df, text_column, args):
    """Preprocess the text data."""
    print(f"\n{'='*80}")
    print(f"Preprocessing text data...")
    print(f"{'='*80}\n")
    
    # Get SVM preprocessing config and customize based on args
    config = get_preprocessing_config('svm')
    
    if args.no_stemming:
        config['stemming'] = False
    if args.no_stopwords:
        config['remove_stopwords'] = False
    
    print(f"Preprocessing configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Preprocess
    df_processed = preprocess(
        df,
        text_column=text_column,
        **config
    )
    
    # Show examples
    print(f"\nExample preprocessed texts:")
    for i in range(min(3, len(df_processed))):
        print(f"\nOriginal: {df[text_column].iloc[i][:100]}...")
        print(f"Processed: {df_processed[text_column].iloc[i][:100]}...")
    
    return df_processed


def create_features(df, text_column, args):
    """Create TF-IDF features and combine with count features."""
    print(f"\n{'='*80}")
    print(f"Creating features...")
    print(f"{'='*80}\n")
    
    # Parse ngram_range
    ngram_min, ngram_max = map(int, args.ngram_range.split(','))
    
    # Create TF-IDF features
    print(f"Creating TF-IDF features...")
    print(f"  Max features: {args.max_features}")
    print(f"  N-gram range: ({ngram_min}, {ngram_max})")
    print(f"  Min DF: {args.min_df}")
    print(f"  Max DF: {args.max_df}")
    
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(ngram_min, ngram_max),
        min_df=args.min_df,
        max_df=args.max_df,
        sublinear_tf=True
    )
    
    tfidf_features = vectorizer.fit_transform(df[text_column]).toarray()
    print(f"TF-IDF shape: {tfidf_features.shape}")
    
    # Add count features if requested
    if args.use_count_features:
        print(f"\nAdding count features...")
        count_features = df[['hate_speech_count', 'offensive_language_count', 'neither_count']].values
        
        # Scale count features if requested
        scaler = None
        if args.scale_features:
            print(f"Scaling count features...")
            scaler = StandardScaler()
            count_features = scaler.fit_transform(count_features)
        
        print(f"Count features shape: {count_features.shape}")
        
        # Concatenate features
        features = np.hstack([tfidf_features, count_features])
        print(f"\nCombined features shape: {features.shape}")
    else:
        features = tfidf_features
        scaler = None
    
    return features, vectorizer, scaler


def train_model(X_train, y_train, args):
    """Train SVM model."""
    print(f"\n{'='*80}")
    print(f"Training SVM model...")
    print(f"{'='*80}\n")
    
    # Convert gamma if it's a number
    gamma = args.gamma
    try:
        gamma = float(gamma)
    except ValueError:
        pass
    
    # Convert class_weight
    class_weight = None if args.class_weight == 'None' or args.class_weight is None else args.class_weight
    
    print(f"SVM Hyperparameters:")
    print(f"  Kernel: {args.kernel}")
    print(f"  C: {args.C}")
    print(f"  Gamma: {gamma}")
    print(f"  Degree: {args.degree}")
    print(f"  Class weight: {class_weight}")
    
    # Create and train model
    model = SVC(
        kernel=args.kernel,
        C=args.C,
        gamma=gamma,
        degree=args.degree,
        class_weight=class_weight,
        random_state=args.random_state,
        verbose=True
    )
    
    print(f"\nTraining on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
    model.fit(X_train, y_train)
    print(f"Training complete!")
    
    return model




def save_model(model, vectorizer, scaler, args, results):
    """Save trained model and components."""
    print(f"\n{'='*80}")
    print(f"Saving model...")
    print(f"{'='*80}\n")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(args.output_dir, 'svm_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {model_path}")
    
    # Save vectorizer
    vectorizer_path = os.path.join(args.output_dir, 'tfidf_vectorizer.pkl')
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer saved to: {vectorizer_path}")
    
    # Save scaler if used
    if scaler is not None:
        scaler_path = os.path.join(args.output_dir, 'feature_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"Scaler saved to: {scaler_path}")
    
    # Save arguments and results
    metadata = {
        'args': vars(args),
        'results': results,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    metadata_path = os.path.join(args.output_dir, 'training_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Metadata saved to: {metadata_path}")
    
    print(f"\nAll files saved to: {args.output_dir}")


def main():
    """Main training pipeline."""
    # Parse arguments
    args = parse_args()
    
    print(f"\n{'#'*80}")
    print(f"# SVM TRAINING PIPELINE FOR HATE SPEECH DETECTION")
    print(f"{'#'*80}\n")
    
    # Load data
    df = load_data(args.data_path)
    
    # Remove rows with missing text
    df = df.dropna(subset=[args.text_column])
    print(f"\nDataset shape after removing nulls: {df.shape}")
    
    # Preprocess text
    df_processed = preprocess_data(df, args.text_column, args)
    
    # Create features
    features, vectorizer, scaler = create_features(df_processed, args.text_column, args)
    labels = df_processed[args.label_column].values
    
    # Split data
    print(f"\n{'='*80}")
    print(f"Splitting data...")
    print(f"{'='*80}\n")
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels
    )
    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print_class_distribution(y_train, 'Train')
    print_class_distribution(y_test, 'Test')
    
    # Train model
    model = train_model(X_train, y_train, args)
    
    # Evaluate model
    results = evaluate_model(model, X_train, y_train, X_test, y_test)
    y_pred = results['test_predictions']
    
    # Save confusion matrix plot
    if args.save_plots:
        plot_confusion_matrix(
            results['confusion_matrix'],
            output_path=os.path.join(args.output_dir, 'confusion_matrix.png'),
            title='Confusion Matrix - SVM Model'
        )
    
    # Save results summary
    save_results_summary(results, args, os.path.join(args.output_dir, 'results_summary.txt'))
    
    # Save model
    save_model(model, vectorizer, scaler, args, results)
    
    print(f"\n{'#'*80}")
    print(f"# TRAINING COMPLETE!")
    print(f"{'#'*80}\n")
    print(f"Final Test Accuracy: {results['metrics']['test_accuracy']:.4f}")
    print(f"Final Test F1 Score: {results['metrics']['test_f1_weighted']:.4f}")
    print(f"\nModel and results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

