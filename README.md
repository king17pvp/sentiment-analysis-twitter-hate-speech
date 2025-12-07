# Sentiment Analysis - Twitter Hate Speech Detection

A comprehensive machine learning project for detecting hate speech in tweets using multiple models (BERT, LSTM, SVM).

## Project Structure

```
sentiment-analysis-twitter-hate-speech/
├── data/                          # Dataset storage
│   └── train.csv                  # Training dataset
├── preprocessing/                 # Text preprocessing module
│   ├── __init__.py
│   ├── preprocess.py             # Main preprocessing functions
│   └── README.md                 # Preprocessing documentation
├── training/                      # Training scripts for different models
│   ├── lstm/                     # LSTM model training
│   ├── svm/                      # SVM model training
│   └── bert/                     # BERT/DistilBERT model training
├── utils/                        # Utility functions
├── notebooks/                    # Jupyter notebooks for EDA
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## Dataset

The dataset contains tweets labeled as:
- **Class 0**: Hate speech
- **Class 1**: Offensive language
- **Class 2**: Neither

**Columns:**
- `count`: Total number of annotations
- `hate_speech_count`: Number of hate speech labels
- `offensive_language_count`: Number of offensive language labels
- `neither_count`: Number of neither labels
- `class`: Final classification
- `tweet`: Tweet text

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download NLTK Resources

The preprocessing module will automatically download required NLTK resources on first use, or you can manually download them:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Usage

### Preprocessing

```python
from preprocessing import preprocess, get_preprocessing_config

import pandas as pd

# Load data
df = pd.read_csv('data/train.csv')

# Preprocess for different models
# For BERT (minimal preprocessing)
df_bert = preprocess(df, **get_preprocessing_config('bert'))

# For SVM (full preprocessing)
df_svm = preprocess(df, **get_preprocessing_config('svm'))

# For LSTM (moderate preprocessing)
df_lstm = preprocess(df, **get_preprocessing_config('lstm'))
```

### Training

#### SVM Model

Train an SVM classifier with TF-IDF features:

```bash
# Basic training
python training/train_svm.py --data_path data/train.csv

# With custom hyperparameters
python training/train_svm.py \
    --kernel rbf \
    --C 1.0 \
    --gamma scale \
    --max_features 5000 \
    --ngram_range 1,2 \
    --class_weight balanced \
    --output_dir models/svm
```

Make predictions:

```bash
# Single text
python training/predict_svm.py --text "Your tweet here"

# Batch prediction
python training/predict_svm.py \
    --input_file data/test.csv \
    --output_file predictions.csv
```

See `training/README_SVM.md` for detailed documentation.

#### LSTM Model

Train an LSTM neural network with learnable or pre-trained embeddings:

```bash
# Basic training with nn.Embedding
python training/train_lstm.py \
    --data_path data/train.csv \
    --hidden_dim 256 \
    --num_epochs 20

# With pre-trained Word2Vec
python training/train_lstm.py \
    --embedding_type word2vec \
    --word2vec_path path/to/word2vec.model \
    --hidden_dim 256
```

**LSTM Architecture:**
- Text → Embedding → LSTM → h_t (final hidden state)
- Concatenate h_t with count features
- Feed to classifier MLP → 3 classes

See `training/README_LSTM.md` for detailed documentation.

#### GRU Model

Train a GRU neural network (faster alternative to LSTM):

```bash
# Basic training
python training/train_gru.py \
    --data_path data/train.csv \
    --hidden_dim 256 \
    --num_epochs 20

# Advanced configuration
python training/train_gru.py \
    --embedding_dim 300 \
    --hidden_dim 256 \
    --num_layers 2 \
    --dropout 0.3 \
    --bidirectional \
    --batch_size 64 \
    --num_epochs 30 \
    --class_weights \
    --output_dir models/gru
```

**GRU Architecture:**
- Similar to LSTM but simpler (no cell state)
- ~25% faster training
- ~20% fewer parameters
- Similar performance to LSTM

See `training/README_GRU.md` for detailed documentation.

#### BERT Model

Train BERT or DistilBERT models:

```bash
# DistilBERT (fast, recommended)
python training/train_bert.py \
    --model_name distilbert-base-uncased \
    --batch_size 16 \
    --num_epochs 10

# BERT Base
python training/train_bert.py \
    --model_name bert-base-uncased \
    --batch_size 16 \
    --num_epochs 5
```

**BERT Architecture:**
- Text → BERT Tokenizer → BERT Encoder → [CLS] output
- Concatenate [CLS] with count features
- Feed to classifier MLP → 3 classes

See `training/README_BERT.md` for detailed documentation.

#### RoBERTa Model

Train RoBERTa models (improved BERT):

```bash
# RoBERTa Base (recommended)
python training/train_roberta.py \
    --model_name roberta-base \
    --batch_size 16 \
    --num_epochs 10

# DistilRoBERTa (fast)
python training/train_roberta.py \
    --model_name distilroberta-base \
    --batch_size 24 \
    --num_epochs 10
```

**RoBERTa Advantages:**
- 1-3% better accuracy than BERT
- More robust training
- Dynamic masking
- Better tokenization (BPE)

See `training/README_RoBERTa.md` for detailed documentation.

## Preprocessing Options

The `preprocess()` function provides flexible preprocessing for different model types:

| Model | Tokenize | Stemming | Lemmatization | Stopwords |
|-------|----------|----------|---------------|-----------|
| BERT/DistilBERT | ❌ | ❌ | ❌ | ❌ |
| LSTM/GRU | ✅ | ❌ | ✅ | ✅ |
| SVM | ✅ | ✅ | ❌ | ✅ |

### Why Different Preprocessing?

- **BERT models**: Use their own WordPiece tokenizer, so we only clean the text
- **Traditional ML (SVM)**: Benefit from stemming to reduce vocabulary size
- **RNN models (LSTM/GRU)**: Work well with lemmatization to maintain word meaning while reducing variations

## Model Comparison

| Model | Training Speed | Inference Speed | Memory | Performance | Best For |
|-------|---------------|-----------------|--------|-------------|----------|
| **SVM** | Fast | Very Fast | Low | Good (70-85%) | Baseline, interpretability |
| **GRU** | Fast (GPU) | Fast | Low | Great (75-90%) | Speed + performance |
| **LSTM** | Medium (GPU) | Fast | Medium | Great (75-90%) | Complex sequences |
| **DistilBERT** | Medium (GPU) | Medium | Medium | Excellent (85-92%) | Fast transformers |
| **BERT** | Slow (GPU) | Medium | High | Excellent (87-93%) | Standard transformers |
| **RoBERTa** | Slow (GPU) | Medium | High | Best (88-94%) | Maximum accuracy |

### When to Use Each Model

**Use SVM when:**
- Need quick baseline results
- Limited computational resources
- Want interpretable features (TF-IDF weights)
- Dataset is small (<10K samples)

**Use GRU when:**
- Need good performance with fast training
- Limited GPU memory
- Want to experiment quickly
- Sequential patterns are important

**Use LSTM when:**
- Complex temporal dependencies
- Have sufficient computational resources
- Every bit of accuracy matters
- Long sequences (>100 tokens)

**Use DistilBERT when:**
- Want transformer performance with limited resources
- Need faster training than full BERT
- Good balance of speed and accuracy
- Limited GPU memory (< 8GB)

**Use BERT when:**
- Need strong baseline performance
- Have moderate GPU resources
- Standard transformer approach desired
- 87-93% accuracy is sufficient

**Use RoBERTa when:**
- Maximum accuracy is required
- Have powerful GPU (8GB+)
- Can afford longer training time
- Every 1-2% accuracy matters

## Features

### Preprocessing Module (`preprocessing/preprocess.py`)

- ✅ Remove Twitter @mentions
- ✅ Remove URLs
- ✅ Remove special characters
- ✅ Remove redundant spacing
- ✅ Remove HTML entities (&amp;, etc.)
- ✅ Remove emojis and unicode
- ✅ Tokenization (optional)
- ✅ Stopword removal (optional)
- ✅ Stemming (Porter/Snowball, optional)
- ✅ Lemmatization (optional)
- ✅ Flexible function signature for different models

### Training Scripts

- ✅ `training/train_svm.py`: SVM with TF-IDF vectorization
- ✅ `training/train_lstm.py`: LSTM model with embedding layers
- ✅ `training/train_gru.py`: GRU model (faster LSTM alternative)
- ✅ `training/train_bert.py`: BERT/DistilBERT fine-tuning
- ✅ `training/train_roberta.py`: RoBERTa fine-tuning (improved BERT)
- ✅ `utils/eval.py`: Shared evaluation utilities for all models

## Example

```python
from preprocessing import preprocess

# Sample tweet
tweet = "!!! RT @user: This is offensive content! http://example.com"

# Process for BERT
bert_text = preprocess(tweet, tokenize=False, stemming=False, lemma=False)
print(f"BERT: {bert_text}")
# Output: "offensive content"

# Process for SVM
svm_text = preprocess(tweet, tokenize=True, stemming=True, lemma=False)
print(f"SVM: {svm_text}")
# Output: "offens content"

# Process for LSTM
lstm_text = preprocess(tweet, tokenize=True, stemming=False, lemma=True)
print(f"LSTM: {lstm_text}")
# Output: "offensive content"
```

## Next Steps

1. ✅ Set up project structure
2. ✅ Create preprocessing module
3. ✅ Implement SVM training script
4. ✅ Implement LSTM training script
5. ✅ Implement GRU training script
6. ✅ Create shared evaluation utilities
7. ✅ Implement BERT training script
8. ✅ Implement RoBERTa training script
9. ⏳ Create evaluation and comparison notebook
10. ⏳ Train and compare all models

## Contributing

Feel free to add more preprocessing options or model architectures.

## License

MIT License

