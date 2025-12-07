## LSTM Training for Hate Speech Detection

This script trains an LSTM (Long Short-Term Memory) neural network for 3-class hate speech detection. It supports both learnable embeddings (`nn.Embedding`) and pre-trained Word2Vec embeddings.

## Architecture

The model follows this architecture:

1. **Embedding Layer**: Converts words to dense vectors
   - Option A: Learnable `nn.Embedding` (trained from scratch)
   - Option B: Pre-trained Word2Vec embeddings (fine-tunable)

2. **LSTM Layers**: Processes sequential text data
   - Supports multiple layers
   - Optional bidirectional processing
   - Dropout for regularization

3. **Feature Concatenation**: Combines LSTM output with count features
   - LSTM final hidden state `h_t`: shape `(batch, hidden_dim)`
   - Count features: shape `(batch, 3)` - hate_speech_count, offensive_language_count, neither_count
   - Combined: shape `(batch, hidden_dim + 3)`

4. **Classifier MLP**: Final classification layers
   - Hidden layer with ReLU activation
   - Output layer for 3 classes

```
Text Input → Embedding → LSTM → h_t (final hidden state)
                                     ↓
Count Features ──────────────────→ Concatenate
                                     ↓
                              Classifier MLP → Output (3 classes)
```

## Usage

### Basic Usage (nn.Embedding)

```bash
python training/train_lstm.py \
    --data_path data/train.csv \
    --embedding_type nn_embedding \
    --hidden_dim 256 \
    --num_epochs 20
```

### Using Pre-trained Word2Vec

```bash
python training/train_lstm.py \
    --data_path data/train.csv \
    --embedding_type word2vec \
    --word2vec_path path/to/word2vec.model \
    --embedding_dim 300 \
    --hidden_dim 256
```

### Advanced Configuration

```bash
python training/train_lstm.py \
    --data_path data/train.csv \
    --embedding_type nn_embedding \
    --embedding_dim 300 \
    --vocab_size 20000 \
    --max_seq_length 100 \
    --hidden_dim 256 \
    --num_layers 2 \
    --dropout 0.3 \
    --bidirectional \
    --use_count_features \
    --classifier_hidden_dim 128 \
    --batch_size 64 \
    --num_epochs 30 \
    --learning_rate 0.001 \
    --class_weights \
    --output_dir models/lstm
```

## Command Line Arguments

### Data Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | `data/train.csv` | Path to training data CSV |
| `--text_column` | str | `tweet` | Column name for text |
| `--label_column` | str | `class` | Column name for labels |
| `--test_size` | float | `0.2` | Test set proportion |
| `--val_size` | float | `0.1` | Validation set proportion |
| `--random_state` | int | `42` | Random seed |

### Embedding Arguments

| Argument | Type | Default | Options | Description |
|----------|------|---------|---------|-------------|
| `--embedding_type` | str | `nn_embedding` | `nn_embedding`, `word2vec` | Embedding type |
| `--word2vec_path` | str | `None` | - | Path to Word2Vec model (required if using word2vec) |
| `--embedding_dim` | int | `300` | - | Embedding dimension |
| `--vocab_size` | int | `20000` | - | Vocabulary size (for nn_embedding) |
| `--max_seq_length` | int | `100` | - | Maximum sequence length |

### LSTM Architecture Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hidden_dim` | int | `256` | LSTM hidden dimension |
| `--num_layers` | int | `2` | Number of LSTM layers |
| `--dropout` | float | `0.3` | Dropout rate |
| `--bidirectional` | flag | `True` | Use bidirectional LSTM |

### Classifier Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--use_count_features` | flag | `True` | Concatenate count features |
| `--scale_features` | flag | `True` | Scale count features |
| `--classifier_hidden_dim` | int | `128` | Classifier hidden dimension |

### Training Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--batch_size` | int | `64` | Batch size |
| `--num_epochs` | int | `20` | Number of epochs |
| `--learning_rate` | float | `0.001` | Learning rate |
| `--weight_decay` | float | `1e-5` | Weight decay (L2 regularization) |
| `--class_weights` | flag | `False` | Use class weights for imbalanced data |
| `--early_stopping_patience` | int | `5` | Early stopping patience |

### Output Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--output_dir` | str | `models/lstm` | Output directory |
| `--save_plots` | flag | `True` | Save training plots |
| `--device` | str | `cuda` | Device (`cuda` or `cpu`) |

## Output Files

The script saves the following to `--output_dir`:

1. **`best_model.pt`**: Trained model weights
2. **`vocabulary.pkl`**: Word to index mappings
3. **`feature_scaler.pkl`**: StandardScaler for count features (if used)
4. **`training_metadata.pkl`**: Training configuration and results
5. **`confusion_matrix.png`**: Confusion matrix visualization
6. **`training_history.png`**: Loss and accuracy curves
7. **`results_summary.txt`**: Text summary of results

## Model Architecture Details

### nn.Embedding vs Word2Vec

| Feature | nn.Embedding | Word2Vec |
|---------|--------------|----------|
| **Training** | Learned during training | Pre-trained on large corpus |
| **Initialization** | Random | Pre-trained vectors |
| **Fine-tuning** | Always trained | Optional (default: enabled) |
| **Vocabulary** | Limited to training data | Broader coverage |
| **Best for** | Smaller datasets, domain-specific | Transfer learning, larger vocab |

### Bidirectional LSTM

When `--bidirectional` is enabled:
- LSTM processes text both forward and backward
- Final hidden state concatenates both directions
- Output dimension: `hidden_dim * 2`
- Better context understanding but slower training

### Count Features

The model concatenates these features with LSTM output:
- `hate_speech_count`: Annotator votes for hate speech
- `offensive_language_count`: Annotator votes for offensive language
- `neither_count`: Annotator votes for neither

These provide annotation agreement information that helps classification.

## Training Process

1. **Data Loading & Preprocessing**
   - Load CSV data
   - Apply LSTM-specific preprocessing (lemmatization, stopword removal)
   - Build vocabulary from training data

2. **Sequence Creation**
   - Convert texts to integer sequences
   - Pad/truncate to `max_seq_length`

3. **Model Initialization**
   - Create embedding layer (nn.Embedding or Word2Vec)
   - Initialize LSTM layers
   - Create classifier MLP

4. **Training Loop**
   - Train for `num_epochs`
   - Validate after each epoch
   - Save best model based on validation loss
   - Early stopping if no improvement

5. **Evaluation**
   - Load best model
   - Evaluate on test set
   - Generate metrics and visualizations

## Hyperparameter Tuning Guide

### Embedding Dimension
- **50-100**: Fast training, may underfit
- **200-300**: Good balance (recommended)
- **400-600**: Better representation, slower

### Hidden Dimension
- **128**: Fast, good for smaller datasets
- **256**: Balanced (recommended)
- **512**: More capacity, risk of overfitting

### Number of Layers
- **1**: Fast, may underfit
- **2**: Good balance (recommended)
- **3-4**: More capacity, slower, may overfit

### Dropout
- **0.1-0.2**: Light regularization
- **0.3-0.4**: Moderate (recommended)
- **0.5+**: Heavy regularization, may underfit

### Sequence Length
- **50**: Short tweets only
- **100**: Balanced (recommended)
- **150-200**: Longer texts, more memory

### Batch Size
- **16-32**: More stable gradients, slower
- **64**: Balanced (recommended)
- **128-256**: Faster training, less stable

## Example Training Sessions

### Quick Experiment
```bash
python training/train_lstm.py \
    --hidden_dim 128 \
    --num_layers 1 \
    --num_epochs 10 \
    --batch_size 128 \
    --output_dir models/lstm_quick
```

### Balanced Configuration (Recommended)
```bash
python training/train_lstm.py \
    --embedding_dim 300 \
    --hidden_dim 256 \
    --num_layers 2 \
    --dropout 0.3 \
    --bidirectional \
    --batch_size 64 \
    --num_epochs 20 \
    --learning_rate 0.001 \
    --class_weights \
    --output_dir models/lstm_balanced
```

### High Performance Configuration
```bash
python training/train_lstm.py \
    --embedding_dim 400 \
    --vocab_size 30000 \
    --hidden_dim 512 \
    --num_layers 3 \
    --dropout 0.4 \
    --bidirectional \
    --classifier_hidden_dim 256 \
    --batch_size 32 \
    --num_epochs 50 \
    --learning_rate 0.0005 \
    --early_stopping_patience 10 \
    --output_dir models/lstm_high_perf
```

### Using Pre-trained Word2Vec
```bash
# Download Word2Vec (GoogleNews vectors)
# wget https://s3.amazonaws.com/dl4j-distribution/GoogleNews-vectors-negative300.bin.gz
# gunzip GoogleNews-vectors-negative300.bin.gz

python training/train_lstm.py \
    --embedding_type word2vec \
    --word2vec_path GoogleNews-vectors-negative300.bin \
    --embedding_dim 300 \
    --hidden_dim 256 \
    --num_layers 2 \
    --output_dir models/lstm_word2vec
```

## Loading and Using the Model

```python
import torch
import pickle
import numpy as np
from preprocessing import preprocess

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = LSTMClassifier(...)  # Initialize with same parameters
model.load_state_dict(torch.load('models/lstm/best_model.pt'))
model.to(device)
model.eval()

# Load vocabulary
with open('models/lstm/vocabulary.pkl', 'rb') as f:
    vocab = pickle.load(f)
    word2idx = vocab['word2idx']

# Load scaler
with open('models/lstm/feature_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Preprocess new text
text = "This is a test tweet"
processed = preprocess(text, tokenize=True, lemma=True)

# Convert to sequence
sequence = texts_to_sequences([processed], word2idx, max_length=100)
sequence = torch.LongTensor(sequence).to(device)

# Count features (example values)
count_features = np.array([[2, 1, 0]])
count_features = scaler.transform(count_features)
count_features = torch.FloatTensor(count_features).to(device)

# Predict
with torch.no_grad():
    logits = model(sequence, count_features)
    prediction = torch.argmax(logits, dim=1).item()

print(f"Prediction: {prediction}")  # 0, 1, or 2
```

## Expected Performance

Typical performance metrics:
- **Accuracy**: 75-90% (depends on configuration)
- **F1 Score**: 0.70-0.85
- **Training Time**:
  - CPU: 30-60 minutes per epoch
  - GPU: 2-5 minutes per epoch

## Troubleshooting

### Training is too slow
- Use GPU (`--device cuda`)
- Reduce `--batch_size`
- Reduce `--hidden_dim` or `--num_layers`
- Use smaller `--vocab_size`

### Model is overfitting
- Increase `--dropout`
- Reduce `--hidden_dim`
- Reduce `--num_layers`
- Add more training data
- Enable `--class_weights`

### Model is underfitting
- Increase `--hidden_dim`
- Increase `--num_layers`
- Increase `--embedding_dim`
- Reduce `--dropout`
- Train for more epochs

### Out of memory
- Reduce `--batch_size`
- Reduce `--hidden_dim`
- Reduce `--max_seq_length`
- Use CPU instead of GPU

### Poor performance on minority class
- Enable `--class_weights`
- Use data augmentation
- Adjust class weight manually in code

## Comparison with SVM

| Aspect | LSTM | SVM |
|--------|------|-----|
| **Training Speed** | Slower (GPU recommended) | Faster |
| **Inference Speed** | Fast with GPU | Very fast |
| **Feature Engineering** | Automatic (learns features) | Manual (TF-IDF) |
| **Sequence Modeling** | Excellent (captures order) | Limited (n-grams) |
| **Interpretability** | Lower | Higher |
| **Small Data** | May overfit | Generally better |
| **Large Data** | Generally better | Slower to train |

## Tips for Best Results

1. **Start Simple**: Begin with default parameters, then tune
2. **Use GPU**: Training is much faster on GPU
3. **Monitor Validation**: Watch for overfitting via validation metrics
4. **Early Stopping**: Let early stopping prevent overfitting
5. **Class Weights**: Use for imbalanced datasets
6. **Bidirectional**: Generally improves performance
7. **Experiment**: Try different configurations and compare results




