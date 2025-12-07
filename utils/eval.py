"""
Evaluation utilities for model training and testing.
Provides common evaluation functions for all models.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
import os


def calculate_metrics(y_true, y_pred, prefix=''):
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        prefix: Prefix for metric names (e.g., 'train_' or 'test_')
        
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {
        f'{prefix}accuracy': accuracy_score(y_true, y_pred),
        f'{prefix}f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        f'{prefix}f1_macro': f1_score(y_true, y_pred, average='macro'),
        f'{prefix}precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        f'{prefix}recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    
    return metrics


def print_metrics(metrics, title='Metrics'):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the metrics section
    """
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}\n")
    
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


def print_classification_report(y_true, y_pred, class_names=None):
    """
    Print detailed classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Optional list of class names
    """
    if class_names is None:
        class_names = ['Hate Speech (0)', 'Offensive Language (1)', 'Neither (2)']
    
    print(f"\n{'='*80}")
    print(f"Classification Report:")
    print(f"{'='*80}\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def evaluate_model(model, X_train, y_train, X_test, y_test, 
                   predict_fn=None, class_names=None):
    """
    Comprehensive model evaluation.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        predict_fn: Optional custom prediction function (for deep learning models)
        class_names: Optional list of class names
        
    Returns:
        dict: Dictionary containing all metrics and predictions
    """
    print(f"\n{'='*80}")
    print(f"Evaluating model...")
    print(f"{'='*80}\n")
    
    # Make predictions
    if predict_fn is not None:
        # Use custom prediction function (for PyTorch/TensorFlow models)
        y_train_pred = predict_fn(model, X_train)
        y_test_pred = predict_fn(model, X_test)
    else:
        # Use sklearn-style predict
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train, y_train_pred, prefix='train_')
    test_metrics = calculate_metrics(y_test, y_test_pred, prefix='test_')
    
    # Combine metrics
    all_metrics = {**train_metrics, **test_metrics}
    
    # Print metrics
    print(f"Training Accuracy: {train_metrics['train_accuracy']:.4f}")
    print(f"Testing Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"\nTraining F1 Score (weighted): {train_metrics['train_f1_weighted']:.4f}")
    print(f"Testing F1 Score (weighted): {test_metrics['test_f1_weighted']:.4f}")
    print(f"\nTraining F1 Score (macro): {train_metrics['train_f1_macro']:.4f}")
    print(f"Testing F1 Score (macro): {test_metrics['test_f1_macro']:.4f}")
    
    # Print classification report
    print_classification_report(y_test, y_test_pred, class_names)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    
    # Results dictionary
    results = {
        'metrics': all_metrics,
        'train_predictions': y_train_pred,
        'test_predictions': y_test_pred,
        'confusion_matrix': cm,
        'classification_report': classification_report(
            y_test, 
            y_test_pred,
            target_names=class_names if class_names else ['Class 0', 'Class 1', 'Class 2'],
            output_dict=True,
            zero_division=0
        )
    }
    
    return results


def plot_confusion_matrix(cm, class_names=None, output_path=None, title='Confusion Matrix'):
    """
    Plot and save confusion matrix.
    
    Args:
        cm: Confusion matrix array
        class_names: Optional list of class names
        output_path: Path to save the plot
        title: Title for the plot
    """
    if class_names is None:
        class_names = ['Hate Speech (0)', 'Offensive (1)', 'Neither (2)']
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to: {output_path}")
    
    plt.close()
    
    return plt


def plot_training_history(history, output_dir=None):
    """
    Plot training history (loss and accuracy curves).
    Useful for deep learning models.
    
    Args:
        history: Dictionary containing 'train_loss', 'val_loss', 'train_acc', 'val_acc' lists
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    if 'val_acc' in history:
        axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {plot_path}")
    
    plt.close()


def print_class_distribution(y, label='Dataset'):
    """
    Print class distribution.
    
    Args:
        y: Labels array
        label: Label for the dataset
    """
    import pandas as pd
    
    print(f"\n{label} class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for class_id, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        print(f"  Class {class_id}: {count:5d} samples ({percentage:5.2f}%)")
    print(f"  Total: {len(y)} samples")


def save_results_summary(results, args, output_path):
    """
    Save a text summary of results.
    
    Args:
        results: Results dictionary from evaluate_model
        args: Training arguments
        output_path: Path to save the summary
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TRAINING RESULTS SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        # Training arguments
        f.write("Training Configuration:\n")
        f.write("-"*80 + "\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        
        # Metrics
        f.write("\n" + "="*80 + "\n")
        f.write("Performance Metrics:\n")
        f.write("-"*80 + "\n")
        for key, value in results['metrics'].items():
            f.write(f"{key}: {value:.4f}\n")
        
        # Classification report
        f.write("\n" + "="*80 + "\n")
        f.write("Classification Report:\n")
        f.write("-"*80 + "\n")
        report = results['classification_report']
        for class_name, metrics in report.items():
            if isinstance(metrics, dict):
                f.write(f"\n{class_name}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric}: {value:.4f}\n")
        
        # Confusion matrix
        f.write("\n" + "="*80 + "\n")
        f.write("Confusion Matrix:\n")
        f.write("-"*80 + "\n")
        f.write(str(results['confusion_matrix']))
        f.write("\n")
    
    print(f"Results summary saved to: {output_path}")

