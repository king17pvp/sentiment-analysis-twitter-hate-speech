# Model Comparison Guide

This document compares the three models implemented in this project for hate speech detection.

## Overview

| Model | Type | Embedding | Feature Engineering | Training Speed | Interpretability |
|-------|------|-----------|-------------------|----------------|------------------|
| **SVM** | Traditional ML | TF-IDF | Manual | Fast | High |
| **LSTM** | Deep Learning | Word Embeddings | Automatic | Medium-Slow | Low |
| **BERT** | Transformer | Contextual | Automatic | Slow | Very Low |

## Model Architectures

### 1. SVM (Support Vector Machine)

```
Text Input
    ↓
Preprocessing (tokenize, stem, remove stopwords)
    ↓
TF-IDF Vectorization (converts to numerical features)
    ↓
Concatenate with count features
    ↓
SVM Classifier → Output (3 classes)
```

**Pros:**
- Fast training and inference
- Works well with small datasets
- Highly interpretable (can analyze feature weights)
- No need for GPU

**Cons:**
- Requires manual feature engineering
- Limited ability to capture sequence information
- Performance plateaus with more data

**Best for:**
- Quick baseline
- Limited computational resources
- Small to medium datasets
- When interpretability is important

### 2. LSTM (Long Short-Term Memory)

```
Text Input
    ↓
Preprocessing (tokenize, lemmatize)
    ↓
Word Embeddings (nn.Embedding or Word2Vec)
    ↓
Bidirectional LSTM Layers
    ↓
Final Hidden State h_t
    ↓
Concatenate with count features
    ↓
MLP Classifier → Output (3 classes)
```

**Pros:**
- Captures sequential information and context
- Learns features automatically
- Flexible architecture (layers, directions, embeddings)
- Can use pre-trained embeddings

**Cons:**
- Slower training (GPU recommended)
- More hyperparameters to tune
- Less interpretable than SVM
- Can overfit on small datasets

**Best for:**
- Medium to large datasets
- When sequence information is important
- When you have GPU available
- Transfer learning with Word2Vec

### 3. BERT (Bidirectional Encoder Representations from Transformers)

```
Text Input
    ↓
Minimal Preprocessing (only cleaning)
    ↓
BERT Tokenizer (WordPiece)
    ↓
Pre-trained BERT/DistilBERT
    ↓
[CLS] Token Representation
    ↓
Concatenate with count features (optional)
    ↓
Classification Head → Output (3 classes)
```

**Pros:**
- State-of-the-art performance
- Captures complex context and semantics
- Pre-trained on massive corpora
- Minimal preprocessing needed

**Cons:**
- Slowest training and inference
- Requires significant GPU memory
- Many hyperparameters
- Least interpretable

**Best for:**
- Maximum performance
- Large datasets
- When computational resources are available
- Production systems with good infrastructure

## Feature Comparison

### Text Preprocessing

| Aspect | SVM | LSTM | BERT |
|--------|-----|------|------|
| **Tokenization** | ✅ Yes | ✅ Yes | ❌ No (uses own tokenizer) |
| **Stemming** | ✅ Yes | ❌ No | ❌ No |
| **Lemmatization** | ❌ No | ✅ Yes | ❌ No |
| **Stopword Removal** | ✅ Yes | ✅ Yes | ❌ No |
| **Special Char Removal** | ✅ Yes | ✅ Yes | ✅ Yes (minimal) |

### Count Features

All three models can incorporate count features:
- `hate_speech_count`
- `offensive_language_count`
- `neither_count`

**SVM**: Concatenated with TF-IDF features
**LSTM**: Concatenated with final hidden state h_t
**BERT**: Concatenated with [CLS] token representation

### Computational Requirements

| Resource | SVM | LSTM | BERT |
|----------|-----|------|------|
| **Training Time (per epoch)** | 1-5 min | 2-10 min | 10-30 min |
| **GPU Required** | ❌ No | ⚠️ Recommended | ✅ Yes |
| **Memory (Training)** | ~1 GB | ~4 GB | ~8-16 GB |
| **Memory (Inference)** | ~100 MB | ~500 MB | ~2 GB |
| **Model Size** | ~10 MB | ~50 MB | ~200-500 MB |

*Times based on ~25K training samples*

## Training Configuration Comparison

### Default Configurations

#### SVM
```bash
python training/train_svm.py \
    --kernel rbf \
    --C 1.0 \
    --gamma scale \
    --max_features 5000 \
    --ngram_range 1,2
```

#### LSTM
```bash
python training/train_lstm.py \
    --embedding_dim 300 \
    --hidden_dim 256 \
    --num_layers 2 \
    --dropout 0.3 \
    --bidirectional \
    --num_epochs 20
```

#### BERT (Coming Soon)
```bash
python training/train_bert.py \
    --model_name distilbert-base-uncased \
    --max_length 128 \
    --batch_size 16 \
    --num_epochs 5
```

## Hyperparameter Sensitivity

### SVM
- **High Impact**: `C`, `kernel`, `max_features`
- **Medium Impact**: `gamma`, `ngram_range`
- **Low Impact**: `min_df`, `max_df`

### LSTM
- **High Impact**: `hidden_dim`, `num_layers`, `learning_rate`
- **Medium Impact**: `dropout`, `embedding_dim`
- **Low Impact**: `batch_size`, `weight_decay`

### BERT
- **High Impact**: `learning_rate`, `num_epochs`
- **Medium Impact**: `batch_size`, `max_length`
- **Low Impact**: `warmup_steps`, `weight_decay`

## Expected Performance

Based on typical hate speech detection datasets:

| Model | Accuracy | F1 Score | Training Time | Inference (1000 samples) |
|-------|----------|----------|---------------|--------------------------|
| **SVM** | 70-85% | 0.65-0.80 | 2-5 min | <1 sec |
| **LSTM** | 75-90% | 0.70-0.85 | 40-100 min | 2-5 sec |
| **BERT** | 85-95% | 0.80-0.92 | 150-300 min | 15-30 sec |

*Performance varies based on dataset quality and hyperparameters*

## When to Use Which Model

### Use SVM if:
- ✅ You need quick results
- ✅ You have limited computational resources
- ✅ Dataset is small (<10K samples)
- ✅ You need to interpret model decisions
- ✅ You're building a baseline

### Use LSTM if:
- ✅ You have GPU available
- ✅ Dataset is medium-large (10K-100K samples)
- ✅ Sequence information is important
- ✅ You can tune hyperparameters
- ✅ You want better performance than SVM

### Use BERT if:
- ✅ You need best possible performance
- ✅ You have significant GPU resources
- ✅ Dataset is large (>50K samples)
- ✅ Inference speed is not critical
- ✅ You're deploying to production with good infrastructure

## Hybrid Approaches

You can also combine models:

1. **Ensemble**: Train all three and average predictions
2. **Stacking**: Use SVM/LSTM features as input to BERT
3. **Cascading**: Use SVM for easy cases, BERT for hard cases
4. **Knowledge Distillation**: Train BERT, distill to LSTM for deployment

## Practical Recommendations

### For Experimentation
1. Start with SVM for quick baseline
2. Move to LSTM if results are promising
3. Try BERT for final optimization

### For Production
- **Low latency required**: SVM
- **Balanced performance**: LSTM
- **Maximum accuracy**: BERT or ensemble

### For Research
- **Interpretability studies**: SVM
- **Architecture exploration**: LSTM
- **Transfer learning**: BERT

## Debugging Tips

### SVM Not Learning
- Try linear kernel first
- Increase `max_features`
- Check class balance, use `class_weight='balanced'`

### LSTM Overfitting
- Increase dropout
- Reduce `hidden_dim` or `num_layers`
- Add more training data
- Use pre-trained embeddings

### BERT Out of Memory
- Reduce `batch_size`
- Reduce `max_length`
- Use DistilBERT instead of BERT-base
- Enable gradient accumulation

## Conclusion

Each model has its strengths:
- **SVM**: Fast, interpretable baseline
- **LSTM**: Good balance of performance and efficiency
- **BERT**: State-of-the-art performance

Choose based on your constraints (time, resources, dataset size) and requirements (accuracy, interpretability, latency).

