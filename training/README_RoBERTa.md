# RoBERTa Training for Hate Speech Detection

This script trains RoBERTa-based models for 3-class hate speech detection using Hugging Face Transformers.

## RoBERTa vs BERT

RoBERTa (Robustly Optimized BERT Approach) is an improved version of BERT with:

| Feature | BERT | RoBERTa |
|---------|------|---------|
| **Training Data** | 16GB | 160GB (10x more) |
| **Training Time** | Shorter | Longer |
| **NSP Task** | Yes | No (removed) |
| **Masking** | Static | Dynamic |
| **Batch Size** | Smaller | Larger |
| **Performance** | Good | Better |
| **Tokenizer** | WordPiece | Byte-Pair Encoding (BPE) |

**Key Differences:**
- RoBERTa removes Next Sentence Prediction (NSP) task
- Uses dynamic masking (different masks each epoch)
- Trained on more data with larger batches
- Generally achieves 1-3% better accuracy than BERT

## Architecture

```
Text Input → RoBERTa Tokenizer → Token IDs
                                    ↓
                              RoBERTa Encoder → [CLS] token output
                                                  ↓
Count Features ───────────────────────────────→ Concatenate
                                                  ↓
                                            Classifier MLP → 3 Classes
```

## Supported Models

| Model | Parameters | Hidden Size | Layers | Best For |
|-------|------------|-------------|--------|----------|
| **distilroberta-base** | 82M | 768 | 6 | Fast, efficient |
| **roberta-base** | 125M | 768 | 12 | Balanced performance |
| **roberta-large** | 355M | 1024 | 24 | Maximum accuracy |

## Usage

### Basic Training (RoBERTa Base - Recommended)

```bash
python training/train_roberta.py \
    --data_path data/train.csv \
    --model_name roberta-base \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda
```

### DistilRoBERTa (Fast)

```bash
python training/train_roberta.py \
    --data_path data/train.csv \
    --model_name distilroberta-base \
    --batch_size 24 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --device cuda
```

### RoBERTa Large (High Performance)

```bash
python training/train_roberta.py \
    --data_path data/train.csv \
    --model_name roberta-large \
    --batch_size 8 \
    --num_epochs 5 \
    --learning_rate 1e-5 \
    --device cuda
```

### Advanced Configuration

```bash
python training/train_roberta.py \
    --data_path data/train.csv \
    --model_name roberta-base \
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
    --output_dir models/roberta
```

### Fine-tuning Strategies

#### Strategy 1: Freeze RoBERTa, Train Classifier Only
```bash
python training/train_roberta.py \
    --model_name roberta-base \
    --freeze_roberta \
    --num_epochs 5 \
    --learning_rate 1e-3
```

#### Strategy 2: Freeze Bottom Layers
```bash
python training/train_roberta.py \
    --model_name roberta-base \
    --freeze_layers 6 \
    --num_epochs 5 \
    --learning_rate 2e-5
```

#### Strategy 3: Full Fine-tuning (Recommended)
```bash
python training/train_roberta.py \
    --model_name roberta-base \
    --num_epochs 10 \
    --learning_rate 2e-5
```

## Command Line Arguments

All arguments are identical to `train_bert.py`. See [README_BERT.md](README_BERT.md) for full documentation.

### Key Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_name` | str | `roberta-base` | Model choice |
| `--batch_size` | int | `16` | Batch size |
| `--num_epochs` | int | `10` | Number of epochs |
| `--learning_rate` | float | `2e-5` | Learning rate |
| `--freeze_roberta` | flag | `False` | Freeze RoBERTa weights |
| `--freeze_layers` | int | `0` | Layers to freeze |

## Output Files

Saved to `--output_dir` (default: `models/roberta`):

1. **`best_model.pt`**: Trained model weights
2. **`tokenizer/`**: Saved tokenizer
3. **`feature_scaler.pkl`**: StandardScaler
4. **`training_metadata.pkl`**: Configuration and results
5. **`confusion_matrix.png`**: Confusion matrix
6. **`training_history.png`**: Training curves
7. **`results_summary.txt`**: Results summary

## Hyperparameter Recommendations

### Learning Rate

| Model | Recommended LR | Range |
|-------|---------------|-------|
| DistilRoBERTa | 2e-5 | 1e-5 to 5e-5 |
| RoBERTa Base | 2e-5 | 1e-5 to 3e-5 |
| RoBERTa Large | 1e-5 | 5e-6 to 2e-5 |

### Batch Size

| GPU Memory | DistilRoBERTa | RoBERTa Base | RoBERTa Large |
|------------|---------------|--------------|---------------|
| 8 GB | 32 | 12 | 4 |
| 12 GB | 48 | 20 | 6 |
| 16 GB | 64 | 24 | 12 |
| 24 GB | 96 | 40 | 20 |

**Note**: RoBERTa uses slightly more memory than BERT due to BPE tokenizer

### Number of Epochs

- **DistilRoBERTa**: 8-15 epochs
- **RoBERTa Base**: 5-10 epochs
- **RoBERTa Large**: 3-5 epochs

## Training Time Estimates

### On NVIDIA RTX 3090 (24GB)

| Model | Batch Size | Epoch Time | Total (10 epochs) |
|-------|------------|------------|-------------------|
| DistilRoBERTa | 32 | ~3 min | ~30 min |
| RoBERTa Base | 16 | ~6 min | ~1 hour |
| RoBERTa Large | 8 | ~15 min | ~2.5 hours |

### On Google Colab (T4 GPU, 16GB)

| Model | Batch Size | Epoch Time | Total (10 epochs) |
|-------|------------|------------|-------------------|
| DistilRoBERTa | 16 | ~6 min | ~1 hour |
| RoBERTa Base | 8 | ~12 min | ~2 hours |
| RoBERTa Large | 4 | ~30 min | ~5 hours |

## Expected Performance

| Model | Accuracy | F1 Score | Model Size |
|-------|----------|----------|------------|
| DistilRoBERTa | 86-92% | 0.84-0.90 | 320 MB |
| RoBERTa Base | 88-94% | 0.86-0.92 | 500 MB |
| RoBERTa Large | 90-96% | 0.88-0.94 | 1.4 GB |

**Note**: RoBERTa typically achieves 1-3% higher accuracy than equivalent BERT models

## RoBERTa Advantages

### 1. Better Performance
- 1-3% higher accuracy on most tasks
- More robust to hyperparameters
- Better out-of-distribution generalization

### 2. Dynamic Masking
- Different masks each epoch
- Model sees more variations
- Reduces overfitting

### 3. No NSP Task
- Simpler training objective
- Better sentence understanding
- Faster training

### 4. Byte-Pair Encoding
- Better handling of rare words
- More efficient vocabulary
- Better subword tokenization

## When to Use RoBERTa vs BERT

### Use RoBERTa when:
- ✅ Maximum accuracy is needed
- ✅ Have sufficient compute resources
- ✅ Working with diverse text
- ✅ Need robust performance

### Use BERT when:
- ✅ Following established baselines
- ✅ Using specific BERT variants (e.g., BioBERT)
- ✅ Need exact reproducibility
- ✅ Limited compute resources (DistilBERT)

**Recommendation**: Use RoBERTa for better performance, BERT for compatibility

## Comparison: All Models

| Model | Speed | Accuracy | Memory | Training Time | Best For |
|-------|-------|----------|--------|---------------|----------|
| **DistilBERT** | ⚡⚡⚡ | 85-92% | 2-3 GB | 30 min | Quick experiments |
| **DistilRoBERTa** | ⚡⚡⚡ | 86-92% | 2-3 GB | 30 min | Fast + accurate |
| **BERT Base** | ⚡⚡ | 87-93% | 4-5 GB | 50 min | Standard baseline |
| **RoBERTa Base** | ⚡⚡ | 88-94% | 5-6 GB | 1 hour | Best balance |
| **BERT Large** | ⚡ | 88-95% | 8-12 GB | 2 hours | High accuracy |
| **RoBERTa Large** | ⚡ | 90-96% | 10-14 GB | 2.5 hours | Maximum accuracy |

## Loading and Using the Model

```python
import torch
import pickle
from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained('models/roberta/tokenizer')

# Load model
model = RoBERTaClassifier(...)  # Initialize with same parameters
model.load_state_dict(torch.load('models/roberta/best_model.pt'))
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Load scaler
with open('models/roberta/feature_scaler.pkl', 'rb') as f:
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

## Troubleshooting

See [README_BERT.md](README_BERT.md) for detailed troubleshooting. RoBERTa has the same issues and solutions as BERT.

### RoBERTa-Specific Tips

1. **Slightly more memory**: Reduce batch size by 2-4 compared to BERT
2. **Better convergence**: Often needs fewer epochs than BERT
3. **Robust to LR**: Less sensitive to learning rate choices
4. **Dynamic masking**: Longer training can help more than BERT

## Performance Tips

### 1. Start with RoBERTa Base
Best balance of speed and accuracy

### 2. Use Default Hyperparameters
RoBERTa is robust, defaults work well

### 3. Monitor Training Carefully
Watch for overfitting after 5-8 epochs

### 4. Consider DistilRoBERTa First
90% of performance, 50% of time

### 5. Use Class Weights
Important for imbalanced datasets

```bash
--class_weights
```

## Academic Papers

- **RoBERTa Paper**: [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)
- **BERT Paper**: [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)

## Comparison: RoBERTa vs Other Models

| vs Model | Advantage | Disadvantage |
|----------|-----------|--------------|
| **vs BERT** | +2-3% accuracy, better training | Slightly more memory |
| **vs LSTM/GRU** | +5-10% accuracy, no feature engineering | Slower, more memory |
| **vs SVM** | +10-20% accuracy, better features | Much slower, more complex |
| **vs GPT** | Better for classification | GPT better for generation |

## Best Practices

1. **Start Small**: Begin with distilroberta-base
2. **Use GPU**: Essential for reasonable training time
3. **Monitor Validation**: Early stopping prevents overfitting
4. **Learning Rate**: 2e-5 is a solid default
5. **Batch Size**: As large as GPU memory allows
6. **Warmup**: Use 10% of training steps
7. **Class Weights**: For imbalanced data
8. **Save Best Model**: Based on validation loss
9. **Compare**: Train both BERT and RoBERTa, compare results
10. **Fine-tune**: Full fine-tuning usually best

## Summary

**RoBERTa** is an improved version of BERT that typically achieves 1-3% better accuracy with similar computational requirements. It's trained on more data, uses dynamic masking, and removes the NSP task. For hate speech detection, RoBERTa Base is recommended as it provides the best balance of speed and accuracy.

**Quick Start:**
```bash
python training/train_roberta.py \
    --model_name roberta-base \
    --batch_size 16 \
    --num_epochs 10 \
    --class_weights \
    --device cuda
```

Happy training! 🚀

