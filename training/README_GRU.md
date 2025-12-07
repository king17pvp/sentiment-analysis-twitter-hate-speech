# GRU Training for Hate Speech Detection

This script trains a GRU (Gated Recurrent Unit) neural network for 3-class hate speech detection. GRU is a simplified variant of LSTM with faster training and fewer parameters.

## GRU vs LSTM

| Feature | GRU | LSTM |
|---------|-----|------|
| **Gates** | 2 gates (reset, update) | 3 gates (input, forget, output) |
| **States** | Only hidden state (h) | Hidden state (h) + Cell state (c) |
| **Parameters** | ~25% fewer parameters | More parameters |
| **Training Speed** | Faster | Slower |
| **Memory** | Less memory | More memory |
| **Performance** | Similar on most tasks | Slightly better on some tasks |
| **Best for** | When speed matters, limited data | When accuracy is critical |

**Key Difference**: GRU has no separate cell state, making it simpler and faster while maintaining similar performance to LSTM.

## Architecture

The model follows this architecture:

1. **Embedding Layer**: Converts words to dense vectors
   - Option A: Learnable `nn.Embedding` (trained from scratch)
   - Option B: Pre-trained Word2Vec embeddings (fine-tunable)

2. **GRU Layers**: Processes sequential text data
   - Simpler than LSTM (no cell state)
   - Supports multiple layers
   - Optional bidirectional processing
   - Dropout for regularization

3. **Feature Concatenation**: Combines GRU output with count features
   - GRU final hidden state `h_t`: shape `(batch, hidden_dim)`
   - Count features: shape `(batch, 3)`
   - Combined: shape `(batch, hidden_dim + 3)`

4. **Classifier MLP**: Final classification layers
   - Hidden layer with ReLU activation
   - Output layer for 3 classes

```
Text Input → Embedding → GRU → h_t (final hidden state)
                                   ↓
Count Features ──────────────────→ Concatenate
                                   ↓
                            Classifier MLP → Output (3 classes)
```

## Usage

### Basic Usage (nn.Embedding)

```bash
python training/train_gru.py \
    --data_path data/train.csv \
    --embedding_type nn_embedding \
    --hidden_dim 256 \
    --num_epochs 20
```

### Using Pre-trained Word2Vec

```bash
python training/train_gru.py \
    --data_path data/train.csv \
    --embedding_type word2vec \
    --word2vec_path path/to/word2vec.model \
    --embedding_dim 300 \
    --hidden_dim 256
```

### Advanced Configuration

```bash
python training/train_gru.py \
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
    --output_dir models/gru
```

## Command Line Arguments

All arguments are identical to `train_lstm.py`. See [README_LSTM.md](README_LSTM.md) for full documentation.

### Key Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hidden_dim` | int | `256` | GRU hidden dimension |
| `--num_layers` | int | `2` | Number of GRU layers |
| `--dropout` | float | `0.3` | Dropout rate |
| `--bidirectional` | flag | `True` | Use bidirectional GRU |
| `--batch_size` | int | `64` | Batch size |
| `--num_epochs` | int | `20` | Number of epochs |
| `--learning_rate` | float | `0.001` | Learning rate |

## Output Files

The script saves the following to `--output_dir`:

1. **`best_model.pt`**: Trained GRU model weights
2. **`vocabulary.pkl`**: Word to index mappings
3. **`feature_scaler.pkl`**: StandardScaler for count features
4. **`training_metadata.pkl`**: Training configuration and results
5. **`confusion_matrix.png`**: Confusion matrix visualization
6. **`training_history.png`**: Loss and accuracy curves
7. **`results_summary.txt`**: Text summary of results

## Why Use GRU?

### Advantages over LSTM:
1. **Faster Training**: ~25% faster due to fewer parameters
2. **Less Memory**: Uses less GPU/CPU memory
3. **Fewer Parameters**: Easier to train on smaller datasets
4. **Similar Performance**: Often achieves comparable accuracy to LSTM

### When to Use GRU:
- ✅ Limited computational resources
- ✅ Need faster training/inference
- ✅ Smaller datasets (less prone to overfitting)
- ✅ Real-time applications requiring speed
- ✅ When LSTM shows no significant advantage

### When to Use LSTM Instead:
- ❌ Very long sequences (LSTM's cell state helps)
- ❌ Complex temporal dependencies
- ❌ When you have abundant computational resources
- ❌ When every 0.1% accuracy matters

## Example Training Sessions

### Quick Experiment
```bash
python training/train_gru.py \
    --hidden_dim 128 \
    --num_layers 1 \
    --num_epochs 10 \
    --batch_size 128 \
    --output_dir models/gru_quick
```

### Balanced Configuration (Recommended)
```bash
python training/train_gru.py \
    --embedding_dim 300 \
    --hidden_dim 256 \
    --num_layers 2 \
    --dropout 0.3 \
    --bidirectional \
    --batch_size 64 \
    --num_epochs 20 \
    --learning_rate 0.001 \
    --class_weights \
    --output_dir models/gru_balanced
```

### High Performance Configuration
```bash
python training/train_gru.py \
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
    --output_dir models/gru_high_perf
```

## Hyperparameter Recommendations for GRU

### Hidden Dimension
Since GRU has fewer parameters, you can often use larger hidden dimensions:
- **256-384**: Good balance (recommended for GRU)
- **512**: More capacity, still efficient

### Number of Layers
GRU often works well with fewer layers:
- **1-2 layers**: Usually sufficient (recommended)
- **3 layers**: For complex tasks

### Dropout
GRU may need slightly less dropout:
- **0.2-0.3**: Recommended for GRU
- **0.4**: If overfitting

## Performance Comparison

### Training Speed (per epoch on same dataset)
- **GRU**: ~2-3 minutes (GPU)
- **LSTM**: ~3-4 minutes (GPU)
- **Speedup**: ~25-30% faster

### Model Size
- **GRU**: ~3-4 MB (typical configuration)
- **LSTM**: ~4-5 MB (same configuration)
- **Reduction**: ~20-25% smaller

### Typical Accuracy
Both models typically achieve similar accuracy (75-90%) on hate speech detection.

## Loading and Using the Model

```python
import torch
import pickle
import numpy as np
from preprocessing import preprocess

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = GRUClassifier(...)  # Initialize with same parameters
model.load_state_dict(torch.load('models/gru/best_model.pt'))
model.to(device)
model.eval()

# Load vocabulary and scaler (same as LSTM)
with open('models/gru/vocabulary.pkl', 'rb') as f:
    vocab = pickle.load(f)
    word2idx = vocab['word2idx']

with open('models/gru/feature_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Preprocess and predict (same as LSTM)
text = "This is a test tweet"
processed = preprocess(text, tokenize=True, lemma=True)

sequence = texts_to_sequences([processed], word2idx, max_length=100)
sequence = torch.LongTensor(sequence).to(device)

count_features = np.array([[2, 1, 0]])
count_features = scaler.transform(count_features)
count_features = torch.FloatTensor(count_features).to(device)

with torch.no_grad():
    logits = model(sequence, count_features)
    prediction = torch.argmax(logits, dim=1).item()

print(f"Prediction: {prediction}")  # 0, 1, or 2
```

## Expected Performance

Typical performance metrics:
- **Accuracy**: 75-90% (similar to LSTM)
- **F1 Score**: 0.70-0.85
- **Training Time**:
  - CPU: 20-45 minutes per epoch
  - GPU: 1.5-4 minutes per epoch (faster than LSTM)

## GRU Internal Mechanism

### Gates

**Reset Gate (r_t)**: Decides how much past information to forget
```
r_t = σ(W_r·[h_{t-1}, x_t])
```

**Update Gate (z_t)**: Decides how much past vs new information
```
z_t = σ(W_z·[h_{t-1}, x_t])
```

**New Hidden State**:
```
h̃_t = tanh(W·[r_t ⊙ h_{t-1}, x_t])
h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
```

### Key Insight
GRU combines LSTM's forget and input gates into a single update gate, and merges cell state with hidden state, resulting in a simpler model.

## Troubleshooting

### Same as LSTM
GRU troubleshooting is identical to LSTM. See [README_LSTM.md](README_LSTM.md) for details.

### GRU-Specific Tips
1. **Try larger hidden_dim**: GRU has fewer parameters, so you can afford larger sizes
2. **Fewer layers often work**: 1-2 layers are usually sufficient
3. **Faster experimentation**: Use GRU for quick prototyping, then try LSTM if needed

## Comparison: GRU vs LSTM vs SVM

| Aspect | GRU | LSTM | SVM |
|--------|-----|------|-----|
| **Training Speed** | Fast (GPU) | Medium (GPU) | Very Fast |
| **Inference Speed** | Fast | Fast | Very Fast |
| **Model Size** | Small | Medium | Very Small |
| **Performance** | 75-90% | 75-90% | 70-85% |
| **Memory Usage** | Low | Medium | Very Low |
| **Ease of Use** | Medium | Medium | Easy |
| **Interpretability** | Low | Low | High |
| **Best for** | Speed + Performance | Complex sequences | Simple baseline |

## When to Choose GRU

Choose GRU when:
1. You want RNN performance but need faster training
2. Working with limited GPU memory
3. Dataset is small-to-medium sized
4. Need to experiment quickly
5. Production deployment requires speed

## Tips for Best Results

1. **Start with GRU**: It's faster to experiment with
2. **Compare with LSTM**: Train both and compare results
3. **Use Bidirectional**: Usually helps performance
4. **Monitor GPU Usage**: GRU should use ~20-25% less memory than LSTM
5. **Class Weights**: Important for imbalanced datasets
6. **Early Stopping**: Prevents overfitting
7. **Try Larger Models**: Since GRU is efficient, you can afford larger architectures

## Resources

- Original Paper: [Learning Phrase Representations using RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078)
- GRU vs LSTM: [Empirical Evaluation](https://arxiv.org/abs/1412.3555)


