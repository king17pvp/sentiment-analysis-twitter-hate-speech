# Text Preprocessing Module

This module provides flexible text preprocessing functions for sentiment analysis and hate speech detection tasks.

## Features

- **Text Cleaning**: Removes URLs, @mentions, special characters, and redundant spacing
- **Tokenization**: Splits text into individual words
- **Stopword Removal**: Removes common English stopwords
- **Stemming**: Reduces words to their root form (Porter or Snowball stemmer)
- **Lemmatization**: Converts words to their base dictionary form

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

The module will automatically download required NLTK resources on first use.

## Usage

### Basic Usage

```python
from preprocessing import preprocess

# Single text
text = "!!! RT @user: This is a sample tweet with @mentions and http://urls.com"
cleaned = preprocess(text)
print(cleaned)
```

### Different Model Requirements

#### For BERT/DistilBERT (Minimal Preprocessing)
```python
# BERT has its own tokenizer, so we only clean the text
preprocessed = preprocess(
    dataset, 
    tokenize=False, 
    stemming=False, 
    lemma=False
)
```

#### For SVM/Traditional ML (Full Preprocessing)
```python
# Traditional ML models benefit from full preprocessing
preprocessed = preprocess(
    dataset, 
    tokenize=True, 
    stemming=True, 
    lemma=False
)
```

#### For LSTM (Moderate Preprocessing)
```python
# LSTM models work well with lemmatization
preprocessed = preprocess(
    dataset, 
    tokenize=True, 
    stemming=False, 
    lemma=True
)
```

### Using Preset Configurations

```python
from preprocessing import preprocess, get_preprocessing_config

# Get recommended config for your model type
bert_config = get_preprocessing_config('bert')
svm_config = get_preprocessing_config('svm')
lstm_config = get_preprocessing_config('lstm')

# Apply preprocessing
preprocessed = preprocess(dataset, **bert_config)
```

### Working with DataFrames

```python
import pandas as pd

# Load dataset
df = pd.read_csv('data/train.csv')

# Preprocess the 'tweet' column
df_processed = preprocess(
    df, 
    text_column='tweet',
    tokenize=True, 
    stemming=True
)
```

### Getting Tokens as Lists

```python
# Useful for custom processing
tokens = preprocess(
    text, 
    tokenize=True, 
    return_tokens=True
)
# Returns: ['list', 'of', 'tokens']
```

## Function Parameters

### `preprocess(dataset, text_column='tweet', tokenize=True, stemming=False, lemma=False, remove_stopwords=True, stemmer_type='porter', return_tokens=False)`

**Parameters:**

- `dataset`: Input data (DataFrame, Series, list, or string)
- `text_column`: Column name if dataset is a DataFrame (default: 'tweet')
- `tokenize`: Whether to tokenize text (default: True)
- `stemming`: Whether to apply stemming (default: False)
- `lemma`: Whether to apply lemmatization (default: False)
- `remove_stopwords`: Whether to remove stopwords (default: True)
- `stemmer_type`: Type of stemmer ('porter' or 'snowball', default: 'porter')
- `return_tokens`: Return as list of tokens vs joined string (default: False)

**Returns:**
- Preprocessed data in the same format as input

## Preprocessing Steps

1. **Text Cleaning** (always applied):
   - Convert to lowercase
   - Remove URLs
   - Remove Twitter @mentions
   - Remove hashtag symbols (keeps text)
   - Remove HTML entities (&amp;, etc.)
   - Remove emojis and unicode characters
   - Remove special characters
   - Remove numbers
   - Remove redundant spacing

2. **Tokenization** (optional):
   - Split text into words
   - Remove stopwords
   - Remove single-character tokens

3. **Stemming** (optional):
   - Reduce words to root form

4. **Lemmatization** (optional):
   - Convert words to dictionary form

## Examples

### Example 1: Preprocessing for Different Models

```python
from preprocessing import preprocess

tweet = "RT @user: I can't believe this happened! Check it out: http://example.com"

# BERT preprocessing
bert_text = preprocess(tweet, tokenize=False, stemming=False, lemma=False)
# Output: "cant believe happened check"

# SVM preprocessing  
svm_text = preprocess(tweet, tokenize=True, stemming=True, lemma=False)
# Output: "cant believ happen check"

# LSTM preprocessing
lstm_text = preprocess(tweet, tokenize=True, stemming=False, lemma=True)
# Output: "cant believe happen check"
```

### Example 2: Batch Processing

```python
import pandas as pd
from preprocessing import preprocess, get_preprocessing_config

# Load data
df = pd.read_csv('data/train.csv')

# Process for SVM
df_svm = preprocess(df, **get_preprocessing_config('svm'))

# Process for BERT
df_bert = preprocess(df, **get_preprocessing_config('bert'))

# Save processed data
df_svm.to_csv('data/train_svm_processed.csv', index=False)
df_bert.to_csv('data/train_bert_processed.csv', index=False)
```

## Testing

Run the module directly to see example outputs:

```bash
python preprocessing/preprocess.py
```

## Model-Specific Recommendations

| Model Type | Tokenize | Stemming | Lemmatization | Remove Stopwords |
|------------|----------|----------|---------------|------------------|
| BERT/DistilBERT | ❌ | ❌ | ❌ | ❌ |
| LSTM | ✅ | ❌ | ✅ | ✅ |
| SVM | ✅ | ✅ | ❌ | ✅ |
| Decision Tree | ✅ | ✅ | ❌ | ✅ |

**Note**: BERT models use their own tokenizer, so preprocessing should be minimal (only text cleaning).






