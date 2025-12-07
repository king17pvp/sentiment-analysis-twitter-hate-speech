"""
GRU Training Script for Hate Speech Detection
Supports both nn.Embedding and pre-trained Word2Vec embeddings
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import pickle
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import preprocess, get_preprocessing_config
from utils.eval import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_history,
    print_class_distribution,
    save_results_summary
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train GRU model for hate speech detection'
    )
    
    # Data arguments
    parser.add_argument('--data_path', type=str, default='data/train.csv',
                        help='Path to training data CSV file')
    parser.add_argument('--text_column', type=str, default='tweet',
                        help='Name of column containing text data')
    parser.add_argument('--label_column', type=str, default='class',
                        help='Name of column containing labels')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Proportion of data for testing (default: 0.2)')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='Proportion of training data for validation (default: 0.1)')
    parser.add_argument('--random_state', type=int, default=42,
                        help='Random state for reproducibility')
    
    # Embedding arguments
    parser.add_argument('--embedding_type', type=str, default='nn_embedding',
                        choices=['nn_embedding', 'word2vec'],
                        help='Type of word embedding (default: nn_embedding)')
    parser.add_argument('--word2vec_path', type=str, default=None,
                        help='Path to pre-trained Word2Vec model (required if embedding_type=word2vec)')
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension (default: 300)')
    parser.add_argument('--vocab_size', type=int, default=20000,
                        help='Vocabulary size for nn_embedding (default: 20000)')
    parser.add_argument('--max_seq_length', type=int, default=100,
                        help='Maximum sequence length (default: 100)')
    
    # GRU architecture arguments
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='GRU hidden dimension (default: 256)')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of GRU layers (default: 2)')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate (default: 0.3)')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                        help='Use bidirectional GRU')
    
    # Classifier arguments
    parser.add_argument('--use_count_features', action='store_true', default=True,
                        help='Concatenate count features with GRU output')
    parser.add_argument('--scale_features', action='store_true', default=True,
                        help='Scale count features')
    parser.add_argument('--classifier_hidden_dim', type=int, default=128,
                        help='Hidden dimension for final classifier (default: 128)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='Number of training epochs (default: 20)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay for optimizer (default: 1e-5)')
    parser.add_argument('--class_weights', action='store_true', default=False,
                        help='Use class weights for imbalanced data')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help='Early stopping patience (default: 5)')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='models/gru',
                        help='Directory to save model and results')
    parser.add_argument('--save_plots', action='store_true', default=True,
                        help='Save training plots')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')
    
    return parser.parse_args()


class TextDataset(Dataset):
    """Dataset for text classification with count features."""
    
    def __init__(self, sequences, count_features, labels):
        self.sequences = sequences
        self.count_features = count_features
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'sequence': torch.LongTensor(self.sequences[idx]),
            'count_features': torch.FloatTensor(self.count_features[idx]),
            'label': torch.LongTensor([self.labels[idx]])[0]
        }


class GRUClassifier(nn.Module):
    """
    GRU-based classifier with optional count features.
    
    Architecture:
        1. Embedding layer (nn.Embedding or pre-trained Word2Vec)
        2. GRU layers (optional bidirectional)
        3. Take final hidden state h_t
        4. Concatenate with count features (optional)
        5. Feed through classifier MLP
    
    Note: GRU is simpler than LSTM - it only has hidden state (no cell state)
    """
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers,
                 num_classes, dropout=0.3, bidirectional=True,
                 pretrained_embeddings=None, num_count_features=0,
                 classifier_hidden_dim=128):
        super(GRUClassifier, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_count_features = num_count_features
        
        # Embedding layer
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,
                freeze=False  # Allow fine-tuning
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # GRU layer
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Calculate GRU output dimension
        gru_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Final classifier
        classifier_input_dim = gru_output_dim + num_count_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_input_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes)
        )
    
    def forward(self, sequences, count_features=None):
        """
        Forward pass.
        
        Args:
            sequences: (batch_size, seq_length)
            count_features: (batch_size, num_count_features)
            
        Returns:
            logits: (batch_size, num_classes)
        """
        # Embedding
        embedded = self.embedding(sequences)  # (batch, seq_len, embedding_dim)
        
        # GRU
        # GRU returns: output, h_n (no cell state like LSTM)
        gru_out, h_n = self.gru(embedded)
        
        # Get final hidden state h_t
        # h_n shape: (num_layers * num_directions, batch, hidden_dim)
        if self.bidirectional:
            # Concatenate forward and backward final hidden states
            h_t = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (batch, hidden_dim * 2)
        else:
            h_t = h_n[-1]  # (batch, hidden_dim)
        
        # Concatenate with count features if provided
        if count_features is not None and self.num_count_features > 0:
            combined = torch.cat([h_t, count_features], dim=1)
        else:
            combined = h_t
        
        # Final classifier
        logits = self.classifier(combined)
        
        return logits


def build_vocabulary(texts, vocab_size):
    """
    Build vocabulary from texts.
    
    Args:
        texts: List of tokenized texts (list of lists)
        vocab_size: Maximum vocabulary size
        
    Returns:
        word2idx: Dictionary mapping words to indices
        idx2word: Dictionary mapping indices to words
    """
    from collections import Counter
    
    # Count word frequencies
    word_freq = Counter()
    for text in texts:
        word_freq.update(text.split())
    
    # Get most common words
    most_common = word_freq.most_common(vocab_size - 2)  # Reserve 0 for pad, 1 for unk
    
    # Build vocabulary
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for idx, (word, _) in enumerate(most_common, start=2):
        word2idx[word] = idx
    
    idx2word = {idx: word for word, idx in word2idx.items()}
    
    return word2idx, idx2word


def texts_to_sequences(texts, word2idx, max_length):
    """
    Convert texts to sequences of indices.
    
    Args:
        texts: List of texts (strings)
        word2idx: Word to index mapping
        max_length: Maximum sequence length
        
    Returns:
        sequences: Numpy array of shape (num_samples, max_length)
    """
    sequences = []
    
    for text in texts:
        words = text.split()
        seq = [word2idx.get(word, 1) for word in words]  # 1 is <UNK>
        
        # Pad or truncate
        if len(seq) < max_length:
            seq = seq + [0] * (max_length - len(seq))  # 0 is <PAD>
        else:
            seq = seq[:max_length]
        
        sequences.append(seq)
    
    return np.array(sequences)


def load_word2vec_embeddings(word2vec_path, word2idx, embedding_dim):
    """
    Load pre-trained Word2Vec embeddings.
    
    Args:
        word2vec_path: Path to Word2Vec model
        word2idx: Word to index mapping
        embedding_dim: Embedding dimension
        
    Returns:
        embeddings: Torch tensor of shape (vocab_size, embedding_dim)
    """
    from gensim.models import Word2Vec, KeyedVectors
    
    print(f"\nLoading Word2Vec embeddings from: {word2vec_path}")
    
    # Try to load as KeyedVectors first, then as Word2Vec model
    try:
        if word2vec_path.endswith('.bin'):
            wv = KeyedVectors.load_word2vec_format(word2vec_path, binary=True)
        else:
            model = Word2Vec.load(word2vec_path)
            wv = model.wv
    except:
        raise ValueError(f"Could not load Word2Vec model from {word2vec_path}")
    
    # Initialize embedding matrix
    vocab_size = len(word2idx)
    embeddings = np.random.randn(vocab_size, embedding_dim) * 0.01
    
    # Fill in embeddings for words in vocabulary
    found = 0
    for word, idx in word2idx.items():
        if word in wv:
            embeddings[idx] = wv[word]
            found += 1
    
    print(f"Found {found}/{vocab_size} words in Word2Vec model ({found/vocab_size*100:.2f}%)")
    
    return torch.FloatTensor(embeddings)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        sequences = batch['sequence'].to(device)
        count_features = batch['count_features'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(sequences, count_features)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        # Calculate accuracy
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate_epoch(model, dataloader, criterion, device):
    """Evaluate for one epoch."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            sequences = batch['sequence'].to(device)
            count_features = batch['count_features'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            logits = model(sequences, count_features)
            loss = criterion(logits, labels)
            
            # Calculate accuracy
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy, np.array(all_predictions), np.array(all_labels)


def predict_fn(model, X, device='cuda'):
    """
    Prediction function for evaluate_model utility.
    
    Args:
        model: Dict containing model, dataloader info
        X: Input features (not used, we use dataloader from model dict)
        device: Device to use
        
    Returns:
        predictions: Numpy array of predictions
    """
    actual_model = model['model']
    sequences = model['sequences']
    count_features = model['count_features']
    batch_size = model['batch_size']
    
    actual_model.eval()
    all_predictions = []
    
    # Create dataloader
    dataset = TextDataset(
        sequences,
        count_features,
        np.zeros(len(sequences))  # Dummy labels
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    with torch.no_grad():
        for batch in dataloader:
            seq = batch['sequence'].to(device)
            cf = batch['count_features'].to(device)
            
            logits = actual_model(seq, cf)
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
    
    return np.array(all_predictions)


def main():
    """Main training pipeline."""
    args = parse_args()
    
    # Set device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    device = torch.device(args.device)
    print(f"\nUsing device: {device}")
    
    print(f"\n{'#'*80}")
    print(f"# GRU TRAINING PIPELINE FOR HATE SPEECH DETECTION")
    print(f"{'#'*80}\n")
    
    # Load data
    print(f"\n{'='*80}")
    print(f"Loading data from: {args.data_path}")
    print(f"{'='*80}\n")
    
    df = pd.read_csv(args.data_path)
    df = df.dropna(subset=[args.text_column])
    print(f"Dataset shape: {df.shape}")
    
    # Preprocess text
    print(f"\n{'='*80}")
    print(f"Preprocessing text...")
    print(f"{'='*80}\n")
    
    config = get_preprocessing_config('lstm')  # Use same config as LSTM
    df_processed = preprocess(df, text_column=args.text_column, **config)
    
    # Build vocabulary
    print(f"\n{'='*80}")
    print(f"Building vocabulary...")
    print(f"{'='*80}\n")
    
    word2idx, idx2word = build_vocabulary(
        df_processed[args.text_column].tolist(),
        args.vocab_size
    )
    print(f"Vocabulary size: {len(word2idx)}")
    
    # Convert texts to sequences
    print(f"\nConverting texts to sequences...")
    sequences = texts_to_sequences(
        df_processed[args.text_column].tolist(),
        word2idx,
        args.max_seq_length
    )
    print(f"Sequences shape: {sequences.shape}")
    
    # Prepare count features
    if args.use_count_features:
        count_features = df[['hate_speech_count', 'offensive_language_count', 'neither_count']].values
        num_count_features = count_features.shape[1]
        
        if args.scale_features:
            scaler = StandardScaler()
            count_features = scaler.fit_transform(count_features)
        else:
            scaler = None
    else:
        count_features = np.zeros((len(df), 0))
        num_count_features = 0
        scaler = None
    
    labels = df[args.label_column].values
    
    # Split data
    print(f"\n{'='*80}")
    print(f"Splitting data...")
    print(f"{'='*80}\n")
    
    X_train, X_test, cf_train, cf_test, y_train, y_test = train_test_split(
        sequences, count_features, labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels
    )
    
    X_train, X_val, cf_train, cf_val, y_train, y_val = train_test_split(
        X_train, cf_train, y_train,
        test_size=args.val_size,
        random_state=args.random_state,
        stratify=y_train
    )
    
    print(f"Train set: {len(X_train)}")
    print(f"Val set: {len(X_val)}")
    print(f"Test set: {len(X_test)}")
    
    print_class_distribution(y_train, 'Train')
    print_class_distribution(y_val, 'Validation')
    print_class_distribution(y_test, 'Test')
    
    # Create dataloaders
    train_dataset = TextDataset(X_train, cf_train, y_train)
    val_dataset = TextDataset(X_val, cf_val, y_val)
    test_dataset = TextDataset(X_test, cf_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Load embeddings if using Word2Vec
    pretrained_embeddings = None
    if args.embedding_type == 'word2vec':
        if args.word2vec_path is None:
            raise ValueError("word2vec_path must be specified when using word2vec embeddings")
        pretrained_embeddings = load_word2vec_embeddings(
            args.word2vec_path,
            word2idx,
            args.embedding_dim
        )
    
    # Create model
    print(f"\n{'='*80}")
    print(f"Creating model...")
    print(f"{'='*80}\n")
    
    model = GRUClassifier(
        vocab_size=len(word2idx),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=3,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        pretrained_embeddings=pretrained_embeddings,
        num_count_features=num_count_features,
        classifier_hidden_dim=args.classifier_hidden_dim
    ).to(device)
    
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss and optimizer
    if args.class_weights:
        class_counts = np.bincount(y_train)
        class_weights = torch.FloatTensor(len(y_train) / (len(class_counts) * class_counts)).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"\nUsing class weights: {class_weights}")
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    
    # Training loop
    print(f"\n{'='*80}")
    print(f"Training model...")
    print(f"{'='*80}\n")
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        print("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, _, _ = evaluate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
            print(f"✓ Saved best model (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pt')))
    
    # Evaluate on test set
    print(f"\n{'='*80}")
    print(f"Evaluating on test set...")
    print(f"{'='*80}\n")
    
    _, _, y_test_pred, _ = evaluate_epoch(model, test_loader, criterion, device)
    
    # Use utility function for comprehensive evaluation
    # Create wrapper for predict_fn
    model_wrapper_train = {
        'model': model,
        'sequences': X_train,
        'count_features': cf_train,
        'batch_size': args.batch_size
    }
    model_wrapper_test = {
        'model': model,
        'sequences': X_test,
        'count_features': cf_test,
        'batch_size': args.batch_size
    }
    
    results = evaluate_model(
        model_wrapper_train,
        None, y_train,
        None, y_test,
        predict_fn=lambda m, X: predict_fn(m, X, device)
    )
    
    # Save plots
    if args.save_plots:
        plot_confusion_matrix(
            results['confusion_matrix'],
            output_path=os.path.join(args.output_dir, 'confusion_matrix.png'),
            title='Confusion Matrix - GRU Model'
        )
        plot_training_history(history, output_dir=args.output_dir)
    
    # Save model and components
    print(f"\n{'='*80}")
    print(f"Saving model and components...")
    print(f"{'='*80}\n")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save vocabulary
    with open(os.path.join(args.output_dir, 'vocabulary.pkl'), 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'idx2word': idx2word}, f)
    print(f"✓ Vocabulary saved")
    
    # Save scaler
    if scaler is not None:
        with open(os.path.join(args.output_dir, 'feature_scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✓ Scaler saved")
    
    # Save metadata
    metadata = {
        'args': vars(args),
        'results': results,
        'history': history,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    with open(os.path.join(args.output_dir, 'training_metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)
    print(f"✓ Metadata saved")
    
    # Save results summary
    save_results_summary(results, args, os.path.join(args.output_dir, 'results_summary.txt'))
    
    print(f"\n{'#'*80}")
    print(f"# TRAINING COMPLETE!")
    print(f"{'#'*80}\n")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Final Test Accuracy: {results['metrics']['test_accuracy']:.4f}")
    print(f"Final Test F1 Score: {results['metrics']['test_f1_weighted']:.4f}")
    print(f"\nAll files saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

