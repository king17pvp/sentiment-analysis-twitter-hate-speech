# SVM Training for Hate Speech Detection

This script trains a Support Vector Machine (SVM) classifier for 3-class hate speech detection using TF-IDF features combined with count features.

## Features

- **TF-IDF Text Embeddings**: Converts preprocessed text into numerical features
- **Count Features**: Includes hate_speech_count, offensive_language_count, neither_count
- **Feature Scaling**: Optional StandardScaler for count features
- **Configurable Hyperparameters**: All SVM parameters can be set via command line
- **Automatic Evaluation**: Generates classification reports and confusion matrices
- **Model Persistence**: Saves trained model, vectorizer, and scaler

## Classes

- **Class 0**: Hate Speech
- **Class 1**: Offensive Language
- **Class 2**: Neither

## Usage

### Basic Usage

```bash
python training/train_svm.py --data_path data/train.csv
```

### With Custom Hyperparameters

```bash
python training/train_svm.py \
    --data_path data/train.csv \
    --kernel rbf \
    --C 1.0 \
    --gamma scale \
    --max_features 5000 \
    --output_dir models/svm
```

### Linear SVM (Faster Training)

```bash
python training/train_svm.py \
    --kernel linear \
    --C 1.0 \
    --max_features 10000 \
    --ngram_range 1,3
```

### RBF Kernel with Class Balancing

```bash
python training/train_svm.py \
    --kernel rbf \
    --C 2.0 \
    --gamma auto \
    --class_weight balanced \
    --max_features 8000
```

### Polynomial Kernel

```bash
python training/train_svm.py \
    --kernel poly \
    --degree 3 \
    --C 1.5 \
    --gamma scale
```

## Command Line Arguments

### Data Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | `data/train.csv` | Path to training data CSV |
| `--text_column` | str | `tweet` | Column name for text data |
| `--label_column` | str | `class` | Column name for labels |
| `--test_size` | float | `0.2` | Test set proportion |
| `--random_state` | int | `42` | Random seed |

### TF-IDF Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--max_features` | int | `5000` | Maximum TF-IDF features |
| `--ngram_range` | str | `1,2` | N-gram range (min,max) |
| `--min_df` | int | `2` | Minimum document frequency |
| `--max_df` | float | `0.9` | Maximum document frequency |

### SVM Hyperparameters

| Argument | Type | Default | Options | Description |
|----------|------|---------|---------|-------------|
| `--kernel` | str | `rbf` | `linear`, `poly`, `rbf`, `sigmoid` | Kernel type |
| `--C` | float | `1.0` | > 0 | Regularization parameter |
| `--gamma` | str | `scale` | `scale`, `auto`, or float | Kernel coefficient |
| `--degree` | int | `3` | ≥ 1 | Degree for poly kernel |
| `--class_weight` | str | `None` | `None`, `balanced` | Class weight strategy |

### Feature Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--use_count_features` | flag | `True` | Include count features |
| `--scale_features` | flag | `True` | Scale count features |

### Output Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--output_dir` | str | `models/svm` | Output directory |
| `--save_plots` | flag | `True` | Save confusion matrix plot |

### Preprocessing Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--no_stemming` | flag | `False` | Disable stemming |
| `--no_stopwords` | flag | `False` | Keep stopwords |

## Output Files

The script saves the following files to `--output_dir`:

1. **`svm_model.pkl`**: Trained SVM model
2. **`tfidf_vectorizer.pkl`**: Fitted TF-IDF vectorizer
3. **`feature_scaler.pkl`**: StandardScaler (if used)
4. **`training_metadata.pkl`**: Training configuration and results
5. **`confusion_matrix.png`**: Confusion matrix visualization

## Feature Engineering

### TF-IDF Features
- Converts text into numerical vectors
- Captures word importance using term frequency and inverse document frequency
- Supports n-grams (unigrams, bigrams, trigrams)

### Count Features
The following features are concatenated with TF-IDF:
- `hate_speech_count`: Number of annotators who labeled as hate speech
- `offensive_language_count`: Number of annotators who labeled as offensive
- `neither_count`: Number of annotators who labeled as neither

These provide additional context about the annotation agreement.

## Kernel Selection Guide

### Linear Kernel
- **Best for**: High-dimensional data, large datasets
- **Speed**: Fastest
- **When to use**: Start here for baseline
- **Hyperparameters**: Only C

```bash
--kernel linear --C 1.0
```

### RBF (Radial Basis Function) Kernel
- **Best for**: Non-linear relationships, medium datasets
- **Speed**: Moderate
- **When to use**: When linear doesn't perform well
- **Hyperparameters**: C and gamma

```bash
--kernel rbf --C 1.0 --gamma scale
```

### Polynomial Kernel
- **Best for**: Specific polynomial relationships
- **Speed**: Slow for high degrees
- **When to use**: Rarely needed, try if RBF fails
- **Hyperparameters**: C, gamma, and degree

```bash
--kernel poly --degree 3 --C 1.0
```

## Hyperparameter Tuning Tips

### C Parameter (Regularization)
- **Higher C**: Less regularization, may overfit
- **Lower C**: More regularization, simpler model
- **Typical range**: 0.01, 0.1, 1.0, 10, 100

### Gamma (for RBF/Poly kernels)
- **Higher gamma**: More complex boundary, may overfit
- **Lower gamma**: Smoother boundary
- **Options**: 
  - `scale`: 1 / (n_features × X.var()) - recommended
  - `auto`: 1 / n_features
  - Custom float value

### Max Features
- **More features**: Better representation, slower training
- **Fewer features**: Faster training, may lose information
- **Typical range**: 1000-10000

### N-gram Range
- **Unigrams only (1,1)**: Single words
- **Unigrams + Bigrams (1,2)**: Captures phrases (recommended)
- **Up to Trigrams (1,3)**: More context, slower

## Example Training Sessions

### Quick Experiment (Fast)
```bash
python training/train_svm.py \
    --kernel linear \
    --max_features 2000 \
    --output_dir models/svm_quick
```

### Balanced Model (Recommended)
```bash
python training/train_svm.py \
    --kernel rbf \
    --C 1.0 \
    --gamma scale \
    --max_features 5000 \
    --ngram_range 1,2 \
    --class_weight balanced \
    --output_dir models/svm_balanced
```

### High Performance (Slower)
```bash
python training/train_svm.py \
    --kernel rbf \
    --C 2.0 \
    --gamma scale \
    --max_features 10000 \
    --ngram_range 1,3 \
    --min_df 1 \
    --output_dir models/svm_high_perf
```

## Loading and Using the Model

```python
import pickle
import numpy as np
from preprocessing import preprocess

# Load model components
with open('models/svm/svm_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/svm/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('models/svm/feature_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Preprocess new text
new_tweet = "This is a test tweet @user"
processed = preprocess(new_tweet, tokenize=True, stemming=True)

# Create TF-IDF features
tfidf_features = vectorizer.transform([processed]).toarray()

# Add count features (example values)
count_features = np.array([[2, 1, 0]])  # hate, offensive, neither counts
if scaler:
    count_features = scaler.transform(count_features)

# Combine features
features = np.hstack([tfidf_features, count_features])

# Predict
prediction = model.predict(features)
print(f"Prediction: {prediction[0]}")  # 0, 1, or 2
```

## Expected Performance

Typical performance metrics:
- **Accuracy**: 70-85% (depends on hyperparameters)
- **F1 Score**: 0.65-0.80
- **Training Time**: 
  - Linear: 1-5 minutes
  - RBF: 5-20 minutes (depending on dataset size)

## Troubleshooting

### Training is too slow
- Use `--kernel linear`
- Reduce `--max_features`
- Reduce n-gram range to `1,1`

### Model is overfitting
- Decrease `--C`
- Increase `--min_df`
- Use `--class_weight balanced`

### Poor performance on minority class
- Use `--class_weight balanced`
- Increase training data for that class
- Try different kernels

### Out of memory
- Reduce `--max_features`
- Use smaller `--ngram_range`
- Process data in batches (requires code modification)





