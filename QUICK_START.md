# Quick Start Guide

This guide helps you quickly train and compare different models for hate speech detection.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Download NLTK resources (first time only)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Training Models

### 1. SVM (Fastest, Good Baseline)

```bash
# Quick training (~5 minutes)
python training/train_svm.py \
    --data_path data/train.csv \
    --kernel rbf \
    --C 1.0 \
    --max_features 5000 \
    --output_dir models/svm

# Make predictions
python training/predict_svm.py \
    --text "Your tweet here" \
    --model_dir models/svm
```

**Expected:** 70-85% accuracy, very fast training

### 2. GRU (Fast RNN, Great Performance)

```bash
# Recommended for most users (~20-30 minutes on GPU)
python training/train_gru.py \
    --data_path data/train.csv \
    --hidden_dim 256 \
    --num_layers 2 \
    --num_epochs 20 \
    --batch_size 64 \
    --device cuda \
    --output_dir models/gru
```

**Expected:** 75-90% accuracy, good speed/performance balance

### 3. LSTM (Best RNN Performance)

```bash
# For maximum RNN performance (~30-40 minutes on GPU)
python training/train_lstm.py \
    --data_path data/train.csv \
    --hidden_dim 256 \
    --num_layers 2 \
    --num_epochs 20 \
    --batch_size 64 \
    --device cuda \
    --output_dir models/lstm
```

**Expected:** 75-90% accuracy, slightly slower than GRU

### 4. BERT/DistilBERT (Transformer)

```bash
# DistilBERT - Fast transformer (~30-50 minutes on GPU)
python training/train_bert.py \
    --model_name distilbert-base-uncased \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda \
    --output_dir models/bert

# BERT Base - Better accuracy (~50 minutes-1 hour on GPU)
python training/train_bert.py \
    --model_name bert-base-uncased \
    --batch_size 16 \
    --num_epochs 5 \
    --device cuda \
    --output_dir models/bert
```

**Expected:** 85-93% accuracy, requires GPU

### 5. RoBERTa (Best Performance)

```bash
# RoBERTa Base - Best overall (~1 hour on GPU)
python training/train_roberta.py \
    --model_name roberta-base \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda \
    --output_dir models/roberta

# DistilRoBERTa - Fast + accurate (~30-40 minutes on GPU)
python training/train_roberta.py \
    --model_name distilroberta-base \
    --batch_size 24 \
    --num_epochs 10 \
    --device cuda \
    --output_dir models/roberta
```

**Expected:** 88-94% accuracy, best performance, requires GPU

## Model Architecture Summary

### SVM Architecture
```
Text → Preprocessing → TF-IDF → Concatenate Count Features → SVM → Prediction
```

### GRU Architecture
```
Text → Preprocessing → Embedding → GRU → h_t → Concatenate Count Features → MLP → Prediction
```

### LSTM Architecture
```
Text → Preprocessing → Embedding → LSTM → h_t → Concatenate Count Features → MLP → Prediction
```

### BERT Architecture
```
Text → Minimal Preprocessing → BERT Tokenizer → BERT Encoder → [CLS] output → 
Concatenate Count Features → MLP → Prediction
```

### RoBERTa Architecture
```
Text → Minimal Preprocessing → RoBERTa Tokenizer → RoBERTa Encoder → [CLS] output → 
Concatenate Count Features → MLP → Prediction
```

## Key Features

All models support:
- ✅ **Count Features**: hate_speech_count, offensive_language_count, neither_count
- ✅ **Feature Concatenation**: Combines text features with count features
- ✅ **3-Class Classification**: Hate Speech (0), Offensive (1), Neither (2)
- ✅ **Comprehensive Evaluation**: Accuracy, F1, precision, recall, confusion matrix
- ✅ **Automatic Saving**: Models, results, plots, and metadata

## Quick Comparison

| Feature | SVM | GRU | LSTM | DistilBERT | BERT | RoBERTa |
|---------|-----|-----|------|------------|------|---------|
| **Setup** | Easy | Medium | Medium | Medium | Medium | Medium |
| **Training Time** | 5 min | 20-30 min | 30-40 min | 30-50 min | 50-60 min | 60-90 min |
| **Accuracy** | 70-85% | 75-90% | 75-90% | 85-92% | 87-93% | 88-94% |
| **Memory** | Low | Low | Medium | Medium | High | High |
| **GPU Required** | No | Recommended | Recommended | Yes | Yes | Yes |
| **Best For** | Baseline | Balance | Sequences | Fast transformer | Standard | Best accuracy |

## Common Commands

### Training with Custom Hyperparameters

**SVM:**
```bash
python training/train_svm.py \
    --kernel linear \
    --C 2.0 \
    --max_features 10000 \
    --ngram_range 1,3 \
    --class_weight balanced
```

**GRU:**
```bash
python training/train_gru.py \
    --hidden_dim 512 \
    --num_layers 3 \
    --dropout 0.4 \
    --batch_size 32 \
    --learning_rate 0.0005 \
    --class_weights
```

**LSTM:**
```bash
python training/train_lstm.py \
    --hidden_dim 512 \
    --num_layers 3 \
    --dropout 0.4 \
    --batch_size 32 \
    --learning_rate 0.0005 \
    --class_weights
```

### Using Pre-trained Word2Vec (GRU/LSTM)

```bash
# Download Word2Vec (GoogleNews)
# wget https://s3.amazonaws.com/dl4j-distribution/GoogleNews-vectors-negative300.bin.gz
# gunzip GoogleNews-vectors-negative300.bin.gz

python training/train_gru.py \
    --embedding_type word2vec \
    --word2vec_path GoogleNews-vectors-negative300.bin \
    --embedding_dim 300
```

## Tips for Best Results

### For All Models
1. **Use class weights** for imbalanced data: `--class_weight balanced` (SVM) or `--class_weights` (GRU/LSTM)
2. **Monitor validation metrics** to detect overfitting
3. **Start with default parameters**, then tune
4. **Compare multiple models** on your specific dataset

### For SVM
- Start with `linear` kernel (fastest)
- Try `rbf` for better performance
- Increase `max_features` for more vocabulary
- Use `ngram_range 1,2` or `1,3` for phrases

### For GRU/LSTM
- Use GPU for faster training: `--device cuda`
- Enable bidirectional: `--bidirectional` (default)
- Monitor early stopping to prevent overfitting
- Try 2-3 layers before going deeper
- Batch size 32-64 works well

## Troubleshooting

### Out of Memory (GRU/LSTM)
```bash
# Reduce batch size
--batch_size 16

# Reduce hidden dimension
--hidden_dim 128

# Reduce sequence length
--max_seq_length 50
```

### Training Too Slow (SVM)
```bash
# Use linear kernel
--kernel linear

# Reduce features
--max_features 2000

# Reduce n-grams
--ngram_range 1,1
```

### Model Overfitting (GRU/LSTM)
```bash
# Increase dropout
--dropout 0.5

# Add weight decay
--weight_decay 1e-4

# Enable class weights
--class_weights

# Reduce model size
--hidden_dim 128 --num_layers 1
```

### Poor Performance on Minority Class
```bash
# SVM
--class_weight balanced

# GRU/LSTM
--class_weights
```

## Output Files

After training, each model saves to its output directory:

```
models/
├── svm/
│   ├── svm_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── feature_scaler.pkl
│   ├── training_metadata.pkl
│   ├── confusion_matrix.png
│   └── results_summary.txt
├── gru/
│   ├── best_model.pt
│   ├── vocabulary.pkl
│   ├── feature_scaler.pkl
│   ├── training_metadata.pkl
│   ├── confusion_matrix.png
│   ├── training_history.png
│   └── results_summary.txt
└── lstm/
    └── (same as GRU)
```

## Next Steps

1. **Train all three models** and compare results
2. **Analyze confusion matrices** to understand errors
3. **Try different hyperparameters** for better performance
4. **Create ensemble** by combining model predictions
5. **Deploy best model** to production

## Getting Help

- **SVM Details**: See `training/README_SVM.md`
- **LSTM Details**: See `training/README_LSTM.md`
- **GRU Details**: See `training/README_GRU.md`
- **BERT Details**: See `training/README_BERT.md`
- **RoBERTa Details**: See `training/README_RoBERTa.md`
- **Preprocessing**: See `preprocessing/README.md`
- **Model Comparison**: See `MODELS_COMPARISON.md`
- **Main README**: See `README.md`

## Example Workflow

```bash
# 1. Train SVM (baseline, ~5 min)
python training/train_svm.py --data_path data/train.csv --output_dir models/svm

# 2. Train GRU (best RNN, ~20-30 min on GPU)
python training/train_gru.py --data_path data/train.csv --device cuda --output_dir models/gru

# 3. Train DistilBERT (fast transformer, ~30-50 min on GPU)
python training/train_bert.py \
    --model_name distilbert-base-uncased \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda \
    --output_dir models/distilbert

# 4. Train RoBERTa (best performance, ~60-90 min on GPU)
python training/train_roberta.py \
    --model_name roberta-base \
    --batch_size 16 \
    --num_epochs 10 \
    --device cuda \
    --output_dir models/roberta

# 5. Compare results
# Check test accuracy in each model's results_summary.txt
cat models/svm/results_summary.txt
cat models/gru/results_summary.txt
cat models/distilbert/results_summary.txt
cat models/roberta/results_summary.txt

# 6. Use best model for predictions
python training/predict_svm.py --text "Your tweet" --model_dir models/svm
```

Happy training! 🚀


