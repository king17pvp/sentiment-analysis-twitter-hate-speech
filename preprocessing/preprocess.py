"""
Text preprocessing module for sentiment analysis and hate speech detection.
Handles various preprocessing steps that can be toggled based on model requirements.
"""

import re
import string
import pandas as pd
import numpy as np
from typing import Union, List
import warnings

# Import NLP libraries
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer



def download_nltk_resources():
    """Download required NLTK resources if not already available."""
    required_resources = [
        'punkt',
        'stopwords',
        'wordnet',
        'omw-1.4',
        'punkt_tab'
    ]
    
    for resource in required_resources:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            try:
                nltk.data.find(f'corpora/{resource}')
            except LookupError:
                try:
                    print(f"Downloading NLTK resource: {resource}")
                    nltk.download(resource, quiet=True)
                except:
                    pass


def clean_text(text):
    """
    Clean text by removing URLs, mentions, special characters, and redundant spacing.
    
    Args:
        text (str): Input text to clean
        
    Returns:
        str: Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove Twitter mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Remove Twitter hashtags (keep the text, remove the #)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove HTML entities (like &amp;, &lt;, etc.)
    text = re.sub(r'&\w+;', '', text)
    
    # Remove emojis and special unicode characters
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    
    # Remove special characters and punctuation (keep only alphanumeric and spaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # Remove numbers (optional - you can comment this out if you want to keep numbers)
    text = re.sub(r'\d+', '', text)
    
    # Remove redundant spacing (multiple spaces to single space)
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading and trailing whitespace
    text = text.strip()
    
    return text


def tokenize_text(text, remove_stopwords=True):
    """
    Tokenize text into words and optionally remove stopwords.
    
    Args:
        text (str): Input text to tokenize
        remove_stopwords (bool): Whether to remove stopwords
        
    Returns:
        list: List of tokens
    """
    if not text:
        return []
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords if requested
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [word for word in tokens if word not in stop_words]
    
    # Remove single character tokens
    tokens = [word for word in tokens if len(word) > 1]
    
    return tokens


def stem_tokens(tokens, stemmer_type='porter'):
    """
    Apply stemming to tokens.
    
    Args:
        tokens (list): List of tokens
        stemmer_type (str): Type of stemmer ('porter' or 'snowball')
        
    Returns:
        list: List of stemmed tokens
    """
    if stemmer_type == 'porter':
        stemmer = PorterStemmer()
    elif stemmer_type == 'snowball':
        stemmer = SnowballStemmer('english')
    else:
        stemmer = PorterStemmer()
    
    return [stemmer.stem(token) for token in tokens]


def lemmatize_tokens(tokens):
    """
    Apply lemmatization to tokens.
    
    Args:
        tokens (list): List of tokens
        
    Returns:
        list: List of lemmatized tokens
    """
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]


def preprocess(dataset, 
               text_column='tweet',
               tokenize=True, 
               stemming=False, 
               lemma=False,
               remove_stopwords=True,
               stemmer_type='porter',
               return_tokens=False):
    """
    Preprocess text data with flexible options for different models.
    
    Args:
        dataset (pd.DataFrame or pd.Series or str or list): 
            Input data - can be a DataFrame, Series, single text, or list of texts
        text_column (str): 
            Name of the column containing text (if dataset is DataFrame)
        tokenize (bool): 
            Whether to tokenize the text (set False for BERT models)
        stemming (bool): 
            Whether to apply stemming (set False for BERT models)
        lemma (bool): 
            Whether to apply lemmatization (set False for BERT models)
        remove_stopwords (bool): 
            Whether to remove stopwords
        stemmer_type (str): 
            Type of stemmer to use ('porter' or 'snowball')
        return_tokens (bool): 
            Whether to return tokens as lists or join them back to strings
            
    Returns:
        pd.DataFrame, pd.Series, list, or str: Preprocessed data in same format as input
        
    Examples:
        # For BERT models (minimal preprocessing)
        preprocessed = preprocess(df, tokenize=False, stemming=False, lemma=False)
        
        # For traditional ML models (full preprocessing)
        preprocessed = preprocess(df, tokenize=True, stemming=True, lemma=False)
        
        # For getting tokens as lists
        preprocessed = preprocess(df, tokenize=True, return_tokens=True)
    """
    # Download NLTK resources if needed
    download_nltk_resources()
    
    # Handle different input types
    is_dataframe = isinstance(dataset, pd.DataFrame)
    is_series = isinstance(dataset, pd.Series)
    is_list = isinstance(dataset, list)
    is_string = isinstance(dataset, str)
    
    # Convert input to list of texts
    if is_dataframe:
        if text_column not in dataset.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
        texts = dataset[text_column].tolist()
        output_df = dataset.copy()
    elif is_series:
        texts = dataset.tolist()
    elif is_list:
        texts = dataset
    elif is_string:
        texts = [dataset]
    else:
        raise ValueError("Input must be DataFrame, Series, list, or string")
    
    # Process each text
    processed_texts = []
    
    for text in texts:
        # Step 1: Clean text (always done)
        cleaned = clean_text(text)
        
        # Step 2: Tokenization (if requested)
        if tokenize:
            tokens = tokenize_text(cleaned, remove_stopwords=remove_stopwords)
            
            # Step 3: Stemming (if requested)
            if stemming and not lemma:
                tokens = stem_tokens(tokens, stemmer_type=stemmer_type)
            
            # Step 4: Lemmatization (if requested)
            if lemma:
                tokens = lemmatize_tokens(tokens)
            
            # Return as tokens or join back to string
            if return_tokens:
                processed_texts.append(tokens)
            else:
                processed_texts.append(' '.join(tokens))
        else:
            # No tokenization - return cleaned text as is
            processed_texts.append(cleaned)
    
    # Return in same format as input
    if is_dataframe:
        output_df[text_column] = processed_texts
        return output_df
    elif is_series:
        return pd.Series(processed_texts, index=dataset.index)
    elif is_list:
        return processed_texts
    elif is_string:
        return processed_texts[0]
    
    return processed_texts


def get_preprocessing_config(model_type):
    """
    Get recommended preprocessing configuration for different model types.
    
    Args:
        model_type (str): Type of model ('bert', 'lstm', 'svm', 'traditional')
        
    Returns:
        dict: Dictionary of preprocessing parameters
    """
    configs = {
        'bert': {
            'tokenize': False,
            'stemming': False,
            'lemma': False,
            'remove_stopwords': False,
            'return_tokens': False
        },
        'distilbert': {
            'tokenize': False,
            'stemming': False,
            'lemma': False,
            'remove_stopwords': False,
            'return_tokens': False
        },
        'lstm': {
            'tokenize': True,
            'stemming': False,
            'lemma': True,
            'remove_stopwords': True,
            'return_tokens': False
        },
        'svm': {
            'tokenize': True,
            'stemming': True,
            'lemma': False,
            'remove_stopwords': True,
            'return_tokens': False
        },
        'traditional': {
            'tokenize': True,
            'stemming': True,
            'lemma': False,
            'remove_stopwords': True,
            'return_tokens': False
        }
    }
    
    return configs.get(model_type.lower(), configs['traditional'])


# Example usage and testing
if __name__ == "__main__":
    # Test with sample tweet
    sample_tweet = "!!! RT @mayasolovely: As a woman you shouldn't complain about cleaning up your house. &amp; as a man you should always take the trash out..."
    
    print("Original text:")
    print(sample_tweet)
    print("\n" + "="*80 + "\n")
    
    # Test different preprocessing configurations
    print("1. BERT preprocessing (minimal):")
    bert_processed = preprocess(sample_tweet, **get_preprocessing_config('bert'))
    print(bert_processed)
    print("\n" + "="*80 + "\n")
    
    print("2. SVM preprocessing (full):")
    svm_processed = preprocess(sample_tweet, **get_preprocessing_config('svm'))
    print(svm_processed)
    print("\n" + "="*80 + "\n")
    
    print("3. LSTM preprocessing:")
    lstm_processed = preprocess(sample_tweet, **get_preprocessing_config('lstm'))
    print(lstm_processed)
    print("\n" + "="*80 + "\n")
    
    print("4. With return_tokens=True:")
    tokens = preprocess(sample_tweet, tokenize=True, return_tokens=True)
    print(tokens)

