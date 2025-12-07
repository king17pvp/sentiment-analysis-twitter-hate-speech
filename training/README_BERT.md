# BERT Training for Hate Speech Detection

This script trains BERT-based models (BERT, DistilBERT) for 3-class hate speech detection using Hugging Face Transformers.

## Architecture

```
Text Input → BERT Tokenizer → Token IDs
                                  ↓
                            BERT Encoder → [CLS] token output
                                              ↓
Count Features ───────────────────────────→ Concatenate
                                              ↓
                                        Classifier MLP → 3 Classes
```

**Key Components:**
1. **BERT Tokenizer**: Converts text to WordPiece tokens
2. **BERT Encoder**: Pre-trained transformer layers
3. **[CLS] Output**: Sentence-level representation from first token
4. **Count Features**: hate_speech_count, offensive_language_count, neither_count
5. **Classifier**: MLP with dropout for final classification

## Supported Models

| Model | Parameters | Hidden Size | Layers | Best For |
|-------|------------|-------------|--------|----------|
| **distilbert-base-uncased** | 66M | 768 | 6 | Fast, good performance |
| **distilbert-base-cased** | 66M | 768 | 6 | Case-sensitive tasks |
| **bert-base-uncased** | 110M | 768 | 12 | Balanced accuracy |
| **bert-base-cased** | 110M | 768 | 12 | Case-sensitive |
| **bert-large-uncased** | 340M | 1024 | 24 | Maximum accuracy |
| **bert-large-cased** | 340M | 1024 | 24 | Best performance |

## Usage

### Basic Training (DistilBERT - Recommended)

```bash
python training/train_bert.py \
    --data_path data/train.csv \
    --model_name distilbert-base-uncased \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda
```

### BERT Base

```bash
python training/train_bert.py \
    --data_path data/train.csv \
    --model_name bert-base-uncased \
    --batch_size 16 \
    --num_epochs 5 \
    --learning_rate 2e-5 \
    --device cuda
```

### BERT Large (High Performance)

```bash
python training/train_bert.py \
    --data_path data/train.csv \
    --model_name bert-large-uncased \
    --batch_size 8 \
    --num_epochs 5 \
    --learning_rate 1e-5 \
    --device cuda
```

### Advanced Configuration

```bash
python training/train_bert.py \
    --data_path data/train.csv \
    --model_name distilbert-base-uncased \
    --max_seq_length 128 \
    --use_count_features \
    --scale_features \
    --classifier_hidden_dim 256 \
    --classifier_dropout 0.3 \
    --batch_size 16 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --class_weights \
    --early_stopping_patience 3 \
    --output_dir models/bert
```

### Fine-tuning Strategies

#### Strategy 1: Freeze BERT, Train Classifier Only (Fast)
```bash
python training/train_bert.py \
    --model_name bert-base-uncased \
    --freeze_bert \
    --num_epochs 5 \
    --learning_rate 1e-3
```

#### Strategy 2: Freeze Bottom Layers
```bash
python training/train_bert.py \
    --model_name bert-base-uncased \
    --freeze_layers 6 \
    --num_epochs 5 \
    --learning_rate 2e-5
```

#### Strategy 3: Full Fine-tuning (Recommended)
```bash
python training/train_bert.py \
    --model_name distilbert-base-uncased \
    --num_epochs 10 \
    --learning_rate 2e-5
```

## Command Line Arguments

### Data Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | `data/train.csv` | Path to training data |
| `--text_column` | str | `tweet` | Text column name |
| `--label_column` | str | `class` | Label column name |
| `--test_size` | float | `0.2` | Test set proportion |
| `--val_size` | float | `0.1` | Validation set proportion |
| `--random_state` | int | `42` | Random seed |

### Model Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_name` | str | `distilbert-base-uncased` | Pre-trained model name |
| `--max_seq_length` | int | `128` | Maximum sequence length |
| `--freeze_bert` | flag | `False` | Freeze all BERT weights |
| `--freeze_layers` | int | `0` | Number of layers to freeze |

### Classifier Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--use_count_features` | flag | `True` | Use count features |
| `--scale_features` | flag | `True` | Scale count features |
| `--classifier_hidden_dim` | int | `256` | Classifier hidden dimension |
| `--classifier_dropout` | float | `0.3` | Classifier dropout |

### Training Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--batch_size` | int | `16` | Batch size |
| `--num_epochs` | int | `10` | Number of epochs |
| `--learning_rate` | float | `2e-5` | Learning rate |
| `--weight_decay` | float | `0.01` | Weight decay (AdamW) |
| `--warmup_steps` | int | `0` | Warmup steps (0=auto) |
| `--warmup_ratio` | float | `0.1` | Warmup ratio |
| `--max_grad_norm` | float | `1.0` | Max gradient norm |
| `--class_weights` | flag | `False` | Use class weights |
| `--early_stopping_patience` | int | `3` | Early stopping patience |

## Output Files

Saved to `--output_dir`:

1. **`best_model.pt`**: Trained model weights
2. **`tokenizer/`**: Saved tokenizer
3. **`feature_scaler.pkl`**: StandardScaler
4. **`training_metadata.pkl`**: Configuration and results
5. **`confusion_matrix.png`**: Confusion matrix plot
6. **`training_history.png`**: Loss/accuracy curves
7. **`results_summary.txt`**: Text summary

## Hyperparameter Recommendations

### Learning Rate

| Model | Recommended LR | Range |
|-------|---------------|-------|
| DistilBERT | 2e-5 | 1e-5 to 5e-5 |
| BERT Base | 2e-5 | 1e-5 to 3e-5 |
| BERT Large | 1e-5 | 5e-6 to 2e-5 |

**Rule**: Larger models need smaller learning rates

### Batch Size

| GPU Memory | DistilBERT | BERT Base | BERT Large |
|------------|------------|-----------|------------|
| 8 GB | 32 | 16 | 4 |
| 12 GB | 48 | 24 | 8 |
| 16 GB | 64 | 32 | 16 |
| 24 GB | 96 | 48 | 24 |

**Tip**: Use gradient accumulation if batch size is too small

### Number of Epochs

- **DistilBERT**: 8-15 epochs
- **BERT Base**: 3-10 epochs
- **BERT Large**: 2-5 epochs

**Rule**: Larger models need fewer epochs

### Sequence Length

- **Tweets** (short text): 128 tokens (recommended)
- **Longer text**: 256-512 tokens
- **Memory constrained**: 64 tokens

## Training Time Estimates

### On NVIDIA RTX 3090 (24GB)

| Model | Batch Size | Epoch Time | Total (10 epochs) |
|-------|------------|------------|-------------------|
| DistilBERT | 32 | ~3 min | ~30 min |
| BERT Base | 16 | ~5 min | ~50 min |
| BERT Large | 8 | ~12 min | ~2 hours |

### On Google Colab (T4 GPU, 16GB)

| Model | Batch Size | Epoch Time | Total (10 epochs) |
|-------|------------|------------|-------------------|
| DistilBERT | 16 | ~5 min | ~50 min |
| BERT Base | 8 | ~10 min | ~1.5 hours |
| BERT Large | 4 | ~25 min | ~4 hours |

## Expected Performance

| Model | Accuracy | F1 Score | Model Size |
|-------|----------|----------|------------|
| DistilBERT | 85-92% | 0.83-0.90 | 260 MB |
| BERT Base | 87-93% | 0.85-0.91 | 440 MB |
| BERT Large | 88-95% | 0.86-0.93 | 1.3 GB |

## Preprocessing

BERT uses minimal preprocessing:
- ✅ Remove URLs, @mentions, special characters
- ✅ Remove redundant spacing
- ❌ No tokenization (BERT has its own tokenizer)
- ❌ No stemming/lemmatization
- ❌ No stopword removal

## Fine-tuning Best Practices

### 1. Start with DistilBERT
- Fastest training
- Good accuracy
- Easy to experiment

### 2. Use Learning Rate Warmup
- Prevents catastrophic forgetting
- Default: 10% of total steps
- Helps stabilize training

### 3. Monitor Validation Loss
- BERT can overfit quickly
- Use early stopping
- 3-5 epochs often sufficient

### 4. Class Weights for Imbalance
```bash
--class_weights
```

### 5. Gradient Clipping
- Default: 1.0
- Prevents exploding gradients
- Important for stable training

## Troubleshooting

### Out of Memory

**Solutions:**
```bash
# Reduce batch size
--batch_size 8

# Reduce sequence length
--max_seq_length 64

# Use DistilBERT instead of BERT
--model_name distilbert-base-uncased

# Use gradient accumulation (modify code)
```

### Training is Too Slow

**Solutions:**
```bash
# Use DistilBERT (2x faster)
--model_name distilbert-base-uncased

# Reduce epochs
--num_epochs 5

# Freeze some layers
--freeze_layers 6
```

### Model is Overfitting

**Solutions:**
```bash
# Increase dropout
--classifier_dropout 0.5

# Reduce epochs
--num_epochs 5

# Early stopping
--early_stopping_patience 2

# Use class weights
--class_weights
```

### Poor Performance

**Solutions:**
```bash
# Train longer
--num_epochs 15

# Use larger model
--model_name bert-base-uncased

# Adjust learning rate
--learning_rate 3e-5

# Full fine-tuning (don't freeze)
# (remove --freeze_bert flag)
```

## Loading and Using the Model

```python
import torch
import pickle
from transformers import AutoTokenizer, AutoModel

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained('models/bert/tokenizer')

# Load model
model = BERTClassifier(...)  # Initialize with same parameters
model.load_state_dict(torch.load('models/bert/best_model.pt'))
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Load scaler
with open('models/bert/feature_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Preprocess and predict
from preprocessing import preprocess

text = "This is a test tweet"
processed = preprocess(text, tokenize=False, stemming=False, lemma=False)

# Tokenize
encoding = tokenizer(
    processed,
    truncation=True,
    padding='max_length',
    max_length=128,
    return_tensors='pt'
)

# Count features (example)
count_features = torch.FloatTensor([[2, 1, 0]])
count_features = torch.FloatTensor(scaler.transform(count_features))

# Move to device
input_ids = encoding['input_ids'].to(device)
attention_mask = encoding['attention_mask'].to(device)
count_features = count_features.to(device)

# Predict
with torch.no_grad():
    logits = model(input_ids, attention_mask, count_features)
    prediction = torch.argmax(logits, dim=1).item()

print(f"Prediction: {prediction}")  # 0, 1, or 2
```

## Comparison: DistilBERT vs BERT vs BERT Large

| Feature | DistilBERT | BERT Base | BERT Large |
|---------|------------|-----------|------------|
| **Speed** | ⚡⚡⚡ | ⚡⚡ | ⚡ |
| **Accuracy** | 85-92% | 87-93% | 88-95% |
| **Memory** | 2-3 GB | 4-5 GB | 8-12 GB |
| **Training Time** | 30 min | 50 min | 2 hours |
| **Best For** | Quick experiments | Balanced | Max accuracy |

**Recommendation**: Start with DistilBERT, upgrade to BERT Base if needed.

## Tips for Best Results

1. **Use GPU**: Training on CPU is impractical
2. **Start Small**: Begin with DistilBERT
3. **Monitor Validation**: Watch for overfitting
4. **Learning Rate**: 2e-5 is a good default
5. **Batch Size**: As large as memory allows
6. **Warmup**: Use 10% warmup steps
7. **Early Stopping**: Patience of 3 works well
8. **Class Weights**: For imbalanced data
9. **Freeze Strategy**: Try freezing for speed
10. **Experiment**: Try different configurations

Happy training! 🚀

