"""
RoBERTa Training Script for Hate Speech Detection
Supports RoBERTa and DistilRoBERTa models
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

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)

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
        description='Train RoBERTa model for hate speech detection'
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
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='roberta-base',
                        choices=[
                            'roberta-base',
                            'roberta-large',
                            'distilroberta-base'
                        ],
                        help='Pre-trained RoBERTa model name (default: roberta-base)')
    parser.add_argument('--max_seq_length', type=int, default=128,
                        help='Maximum sequence length (default: 128)')
    parser.add_argument('--freeze_roberta', action='store_true', default=False,
                        help='Freeze RoBERTa weights (only train classifier)')
    parser.add_argument('--freeze_layers', type=int, default=0,
                        help='Number of RoBERTa layers to freeze from bottom (default: 0)')
    
    # Classifier arguments
    parser.add_argument('--use_count_features', action='store_true', default=True,
                        help='Concatenate count features with RoBERTa [CLS] output')
    parser.add_argument('--scale_features', action='store_true', default=True,
                        help='Scale count features')
    parser.add_argument('--classifier_hidden_dim', type=int, default=256,
                        help='Hidden dimension for classifier MLP (default: 256)')
    parser.add_argument('--classifier_dropout', type=float, default=0.3,
                        help='Dropout rate for classifier (default: 0.3)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size (default: 16)')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='Number of training epochs (default: 10)')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate (default: 2e-5)')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay for optimizer (default: 0.01)')
    parser.add_argument('--warmup_steps', type=int, default=0,
                        help='Number of warmup steps for learning rate scheduler (default: 0)')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Ratio of warmup steps to total steps (default: 0.1)')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Maximum gradient norm for clipping (default: 1.0)')
    parser.add_argument('--class_weights', action='store_true', default=False,
                        help='Use class weights for imbalanced data')
    parser.add_argument('--early_stopping_patience', type=int, default=3,
                        help='Early stopping patience (default: 3)')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='models/roberta',
                        help='Directory to save model and results')
    parser.add_argument('--save_plots', action='store_true', default=True,
                        help='Save training plots')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')
    
    return parser.parse_args()


class TextDataset(Dataset):
    """Dataset for RoBERTa with count features."""
    
    def __init__(self, encodings, count_features, labels):
        self.encodings = encodings
        self.count_features = count_features
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['count_features'] = torch.FloatTensor(self.count_features[idx])
        item['labels'] = torch.LongTensor([self.labels[idx]])[0]
        return item


class RoBERTaClassifier(nn.Module):
    """
    RoBERTa-based classifier with optional count features.
    
    Architecture:
        1. RoBERTa encoder (pre-trained)
        2. Take [CLS] token output (first token in RoBERTa, like BERT)
        3. Concatenate with count features (optional)
        4. Feed through classifier MLP
    
    Note: RoBERTa is similar to BERT but trained differently (no NSP task, 
    dynamic masking, larger batches, more data)
    """
    
    def __init__(self, model_name, num_classes, num_count_features=0,
                 classifier_hidden_dim=256, classifier_dropout=0.3,
                 freeze_roberta=False, freeze_layers=0):
        super(RoBERTaClassifier, self).__init__()
        
        self.num_count_features = num_count_features
        
        # Load pre-trained RoBERTa
        self.roberta = AutoModel.from_pretrained(model_name)
        
        # Freeze RoBERTa weights if specified
        if freeze_roberta:
            for param in self.roberta.parameters():
                param.requires_grad = False
        elif freeze_layers > 0:
            # Freeze specific layers from bottom
            if hasattr(self.roberta, 'embeddings'):
                for param in self.roberta.embeddings.parameters():
                    param.requires_grad = False
            
            if hasattr(self.roberta, 'encoder'):
                for i in range(freeze_layers):
                    if i < len(self.roberta.encoder.layer):
                        for param in self.roberta.encoder.layer[i].parameters():
                            param.requires_grad = False
        
        # Get RoBERTa hidden size
        roberta_hidden_size = self.roberta.config.hidden_size
        
        # Classifier
        classifier_input_dim = roberta_hidden_size + num_count_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_input_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_hidden_dim, num_classes)
        )
    
    def forward(self, input_ids, attention_mask, count_features=None):
        """
        Forward pass.
        
        Args:
            input_ids: (batch_size, seq_length)
            attention_mask: (batch_size, seq_length)
            count_features: (batch_size, num_count_features)
            
        Returns:
            logits: (batch_size, num_classes)
        """
        # Get RoBERTa output
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        
        # Get [CLS] token output (first token, same as BERT)
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_size)
        
        # Concatenate with count features if provided
        if count_features is not None and self.num_count_features > 0:
            combined = torch.cat([cls_output, count_features], dim=1)
        else:
            combined = cls_output
        
        # Classifier
        logits = self.classifier(combined)
        
        return logits


def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, max_grad_norm):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        count_features = batch['count_features'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, count_features)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        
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
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            count_features = batch['count_features'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask, count_features)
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


def predict_fn(model_wrapper, X, device='cuda'):
    """
    Prediction function for evaluate_model utility.
    
    Args:
        model_wrapper: Dict containing model, dataloader info
        X: Input features (not used, we use dataloader from model dict)
        device: Device to use
        
    Returns:
        predictions: Numpy array of predictions
    """
    model = model_wrapper['model']
    dataloader = model_wrapper['dataloader']
    
    model.eval()
    all_predictions = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            count_features = batch['count_features'].to(device)
            
            logits = model(input_ids, attention_mask, count_features)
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
    print(f"# RoBERTa TRAINING PIPELINE FOR HATE SPEECH DETECTION")
    print(f"{'#'*80}\n")
    print(f"Model: {args.model_name}")
    
    # Load data
    print(f"\n{'='*80}")
    print(f"Loading data from: {args.data_path}")
    print(f"{'='*80}\n")
    
    df = pd.read_csv(args.data_path)
    df = df.dropna(subset=[args.text_column])
    print(f"Dataset shape: {df.shape}")
    
    # Preprocess text (minimal for RoBERTa)
    print(f"\n{'='*80}")
    print(f"Preprocessing text...")
    print(f"{'='*80}\n")
    
    config = get_preprocessing_config('bert')  # Use same config as BERT
    df_processed = preprocess(df, text_column=args.text_column, **config)
    
    # Initialize tokenizer
    print(f"\n{'='*80}")
    print(f"Loading tokenizer: {args.model_name}")
    print(f"{'='*80}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Tokenize texts
    print(f"Tokenizing texts...")
    texts = df_processed[args.text_column].tolist()
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=args.max_seq_length,
        return_tensors='pt'
    )
    
    # Convert to dict of lists for dataset
    encodings_dict = {key: val.numpy() for key, val in encodings.items()}
    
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
    
    # Create indices for splitting
    indices = np.arange(len(labels))
    train_idx, test_idx, y_train, y_test = train_test_split(
        indices, labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels
    )
    
    train_idx, val_idx, y_train, y_val = train_test_split(
        train_idx, y_train,
        test_size=args.val_size,
        random_state=args.random_state,
        stratify=y_train
    )
    
    print(f"Train set: {len(train_idx)}")
    print(f"Val set: {len(val_idx)}")
    print(f"Test set: {len(test_idx)}")
    
    print_class_distribution(y_train, 'Train')
    print_class_distribution(y_val, 'Validation')
    print_class_distribution(y_test, 'Test')
    
    # Create datasets
    train_encodings = {key: val[train_idx] for key, val in encodings_dict.items()}
    val_encodings = {key: val[val_idx] for key, val in encodings_dict.items()}
    test_encodings = {key: val[test_idx] for key, val in encodings_dict.items()}
    
    train_dataset = TextDataset(train_encodings, count_features[train_idx], y_train)
    val_dataset = TextDataset(val_encodings, count_features[val_idx], y_val)
    test_dataset = TextDataset(test_encodings, count_features[test_idx], y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print(f"\n{'='*80}")
    print(f"Creating model...")
    print(f"{'='*80}\n")
    
    model = RoBERTaClassifier(
        model_name=args.model_name,
        num_classes=3,
        num_count_features=num_count_features,
        classifier_hidden_dim=args.classifier_hidden_dim,
        classifier_dropout=args.classifier_dropout,
        freeze_roberta=args.freeze_roberta,
        freeze_layers=args.freeze_layers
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
    
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    total_steps = len(train_loader) * args.num_epochs
    if args.warmup_steps == 0:
        warmup_steps = int(total_steps * args.warmup_ratio)
    else:
        warmup_steps = args.warmup_steps
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"\nTotal training steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    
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
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, args.max_grad_norm
        )
        
        # Validate
        val_loss, val_acc, _, _ = evaluate_epoch(model, val_loader, criterion, device)
        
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
    model_wrapper_train = {'model': model, 'dataloader': train_loader}
    model_wrapper_test = {'model': model, 'dataloader': test_loader}
    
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
            title=f'Confusion Matrix - {args.model_name}'
        )
        plot_training_history(history, output_dir=args.output_dir)
    
    # Save model and components
    print(f"\n{'='*80}")
    print(f"Saving model and components...")
    print(f"{'='*80}\n")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save tokenizer
    tokenizer.save_pretrained(os.path.join(args.output_dir, 'tokenizer'))
    print(f"✓ Tokenizer saved")
    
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

