"""
Inference script for trained SVM model
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import preprocess, get_preprocessing_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Make predictions using trained SVM model'
    )
    
    parser.add_argument(
        '--model_dir',
        type=str,
        default='models/svm',
        help='Directory containing trained model files'
    )
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Single text to classify'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default=None,
        help='CSV file with texts to classify'
    )
    parser.add_argument(
        '--text_column',
        type=str,
        default='tweet',
        help='Column name for text data in CSV'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=None,
        help='Output file to save predictions'
    )
    
    return parser.parse_args()


def load_model_components(model_dir):
    """Load trained model and components."""
    print(f"\nLoading model from: {model_dir}")
    
    # Load model
    model_path = os.path.join(model_dir, 'svm_model.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"✓ Model loaded")
    
    # Load vectorizer
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    print(f"✓ Vectorizer loaded")
    
    # Load scaler (if exists)
    scaler_path = os.path.join(model_dir, 'feature_scaler.pkl')
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(f"✓ Scaler loaded")
    
    # Load metadata
    metadata_path = os.path.join(model_dir, 'training_metadata.pkl')
    metadata = None
    if os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        print(f"✓ Metadata loaded")
        print(f"\nModel trained on: {metadata['timestamp']}")
        print(f"Test accuracy: {metadata['results']['test_accuracy']:.4f}")
    
    return model, vectorizer, scaler, metadata


def preprocess_text(text, use_count_features=False, count_values=None):
    """Preprocess text for prediction."""
    # Use SVM preprocessing config
    config = get_preprocessing_config('svm')
    processed = preprocess(text, **config)
    
    return processed


def create_features(texts, vectorizer, scaler, count_features=None):
    """Create features from texts."""
    # Create TF-IDF features
    tfidf_features = vectorizer.transform(texts).toarray()
    
    # Add count features if provided
    if count_features is not None and scaler is not None:
        count_features_scaled = scaler.transform(count_features)
        features = np.hstack([tfidf_features, count_features_scaled])
    elif count_features is not None:
        features = np.hstack([tfidf_features, count_features])
    else:
        features = tfidf_features
    
    return features


def get_class_name(class_id):
    """Convert class ID to name."""
    class_names = {
        0: 'Hate Speech',
        1: 'Offensive Language',
        2: 'Neither'
    }
    return class_names.get(class_id, 'Unknown')


def predict_single(text, model, vectorizer, scaler, count_values=None):
    """Predict class for a single text."""
    # Preprocess
    processed = preprocess_text(text)
    
    # Create features
    if count_values is not None:
        count_features = np.array([count_values])
    else:
        # Use neutral values if not provided
        count_features = np.array([[0, 0, 0]])
    
    features = create_features([processed], vectorizer, scaler, count_features)
    
    # Predict
    prediction = model.predict(features)[0]
    
    return prediction, processed


def predict_batch(df, text_column, model, vectorizer, scaler):
    """Predict classes for multiple texts."""
    # Check if count features are available
    has_count_features = all(
        col in df.columns 
        for col in ['hate_speech_count', 'offensive_language_count', 'neither_count']
    )
    
    # Preprocess texts
    print(f"\nPreprocessing {len(df)} texts...")
    config = get_preprocessing_config('svm')
    df_processed = preprocess(df, text_column=text_column, **config)
    
    # Create features
    print(f"Creating features...")
    if has_count_features:
        count_features = df[['hate_speech_count', 'offensive_language_count', 'neither_count']].values
    else:
        count_features = None
    
    features = create_features(
        df_processed[text_column].tolist(),
        vectorizer,
        scaler,
        count_features
    )
    
    # Predict
    print(f"Making predictions...")
    predictions = model.predict(features)
    
    return predictions, df_processed


def main():
    """Main prediction pipeline."""
    args = parse_args()
    
    # Load model
    model, vectorizer, scaler, metadata = load_model_components(args.model_dir)
    
    # Single text prediction
    if args.text:
        print(f"\n{'='*80}")
        print(f"Single Text Prediction")
        print(f"{'='*80}\n")
        
        print(f"Original text: {args.text}")
        
        prediction, processed = predict_single(args.text, model, vectorizer, scaler)
        
        print(f"Preprocessed: {processed}")
        print(f"\nPrediction: Class {prediction} - {get_class_name(prediction)}")
    
    # Batch prediction
    elif args.input_file:
        print(f"\n{'='*80}")
        print(f"Batch Prediction")
        print(f"{'='*80}\n")
        
        print(f"Loading data from: {args.input_file}")
        df = pd.read_csv(args.input_file)
        print(f"Loaded {len(df)} rows")
        
        predictions, df_processed = predict_batch(
            df,
            args.text_column,
            model,
            vectorizer,
            scaler
        )
        
        # Add predictions to dataframe
        df['predicted_class'] = predictions
        df['predicted_label'] = [get_class_name(pred) for pred in predictions]
        df['preprocessed_text'] = df_processed[args.text_column]
        
        print(f"\nPrediction distribution:")
        print(df['predicted_label'].value_counts())
        
        # Show examples
        print(f"\nExample predictions:")
        for i in range(min(5, len(df))):
            print(f"\n{i+1}. Original: {df[args.text_column].iloc[i][:80]}...")
            print(f"   Prediction: {df['predicted_label'].iloc[i]}")
        
        # Save if output file specified
        if args.output_file:
            df.to_csv(args.output_file, index=False)
            print(f"\nPredictions saved to: {args.output_file}")
        else:
            print(f"\nTo save predictions, use --output_file argument")
    
    else:
        print("\nError: Please provide either --text or --input_file")
        print("\nExamples:")
        print("  Single text: python training/predict_svm.py --text 'Your tweet here'")
        print("  Batch: python training/predict_svm.py --input_file data/test.csv --output_file predictions.csv")


if __name__ == "__main__":
    main()





