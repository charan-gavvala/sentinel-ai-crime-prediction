"""Training script for GAT model on Chicago crime data."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import json
import csv
from datetime import datetime
from loguru import logger
import matplotlib.pyplot as plt

from src.models.gat_model_new import CrimeGAT
from src.graph.pyg_loader import load_graph_for_training
from src.config import Config
from src.utils import Timer, setup_logging


def load_chicago_data(csv_path: Path) -> HeteroData:
    """
    Load and preprocess Chicago crime data, build graph.
    
    Args:
        csv_path: Path to Chicago crime CSV
        
    Returns:
        HeteroData object for training
    """
    logger.info(f"Loading Chicago crime data from {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} crime records")
    
    # Preprocessing
    df = df.dropna(subset=['Latitude', 'Longitude'])
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[df['Date'].dt.year >= 2015]  # Filter to recent years
    
    # Create zone IDs
    df['zone_id'] = df['Latitude'].round(3).astype(str) + '_' + df['Longitude'].round(3).astype(str)
    
    # Create severity mapping
    severity_map = {
        'ASSAULT': 'high',
        'BATTERY': 'high', 
        'ROBBERY': 'critical',
        'HOMICIDE': 'critical',
        'CRIMINAL SEXUAL ASSAULT': 'critical',
        'THEFT': 'medium',
        'BURGLARY': 'medium',
        'MOTOR VEHICLE THEFT': 'medium',
        'CRIMINAL DAMAGE': 'low',
        'NARCOTICS': 'medium',
        'OTHER OFFENSE': 'low'
    }
    
    df['severity'] = df['Primary Type'].map(severity_map).fillna('low')
    
    logger.info(f"Preprocessed data: {len(df)} records, {df['zone_id'].nunique()} zones")
    
    # For now, load graph from Neo4j (would populate from CSV in production)
    logger.info("Loading graph from Neo4j...")
    data = load_graph_for_training(hours_back=168)  # 1 week of data
    
    # Create labels (binary: high risk vs low risk)
    # This is simplified - would need proper label generation
    if 'Location' in data.node_types:
        num_locations = data['Location'].num_nodes
        # Create synthetic labels for demonstration
        labels = torch.randint(0, 2, (num_locations,), dtype=torch.float)
        data['Location'].y = labels
    
    return data


def train_epoch(model: CrimeGAT, data: HeteroData, optimizer: optim.Adam, criterion: nn.BCELoss) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: GAT model
        data: Training data
        optimizer: Optimizer
        criterion: Loss function
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # Move data to device
    device = Config.get_device()
    data = data.to(device)
    
    optimizer.zero_grad()
    
    # Forward pass
    x_dict = model(data.x_dict, data.edge_index_dict)
    
    # Get Location node predictions and labels
    if 'Location' in x_dict and hasattr(data['Location'], 'y'):
        pred = x_dict['Location'].squeeze()
        y = data['Location'].y
        
        # Calculate loss
        loss = criterion(pred, y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss = loss.item()
        num_batches = 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def evaluate(model: CrimeGAT, data: HeteroData, split: str = 'test') -> dict:
    """
    Evaluate model performance.
    
    Args:
        model: Trained GAT model
        data: Test data
        split: Data split name
        
    Returns:
        Dictionary of metrics (precision, recall, f1, auc)
    """
    model.eval()
    device = Config.get_device()
    data = data.to(device)
    
    with torch.no_grad():
        # Forward pass
        x_dict = model(data.x_dict, data.edge_index_dict)
        
        if 'Location' in x_dict and hasattr(data['Location'], 'y'):
            pred = x_dict['Location'].squeeze()
            y = data['Location'].y.cpu().numpy()
            
            # Convert predictions to binary
            pred_binary = (pred > 0.5).cpu().numpy()
            pred_proba = pred.cpu().numpy()
            
            # Calculate metrics
            precision = precision_score(y, pred_binary, average='binary', zero_division=0)
            recall = recall_score(y, pred_binary, average='binary', zero_division=0)
            f1 = f1_score(y, pred_binary, average='binary', zero_division=0)
            auc = roc_auc_score(y, pred_proba) if len(np.unique(y)) > 1 else 0.5
            
            metrics = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc
            }
            
            logger.info(f"{split} metrics: {metrics}")
            return metrics
    
    return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}


def main():
    """Main training loop."""
    setup_logging("INFO")
    logger.info("Starting GAT training...")
    
    # Configuration
    device = Config.get_device()
    logger.info(f"Using device: {device}")
    
    # Load data
    csv_path = Path("data/raw/chicago_crime.csv")
    if not csv_path.exists():
        logger.error(f"Chicago crime data not found at {csv_path}")
        logger.info("Please download Chicago crime dataset from data.cityofchicago.org")
        return
    
    data = load_chicago_data(csv_path)
    
    # Get input dimensions
    in_channels = {}
    for node_type in data.node_types():
        if hasattr(data[node_type], 'x'):
            in_channels[node_type] = data[node_type].x.shape[1]
    
    logger.info(f"Input channels: {in_channels}")
    
    # Create model
    model = CrimeGAT(
        in_channels=in_channels,
        hidden_channels=64,
        out_channels=1,
        heads=8
    )
    
    logger.info(f"Model: {model}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Training setup
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # Training loop
    epochs = 100
    best_f1 = 0.0
    best_model_state = None
    train_losses = []
    val_metrics = []
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Metrics log
    metrics_log = []
    metrics_log.append(['epoch', 'train_loss', 'val_precision', 'val_recall', 'val_f1', 'val_auc'])
    
    logger.info(f"Starting training for {epochs} epochs...")
    
    with Timer("GAT Training"):
        for epoch in range(epochs):
            # Train
            train_loss = train_epoch(model, data, optimizer, criterion)
            train_losses.append(train_loss)
            
            # Evaluate
            metrics = evaluate(model, data, split='val')
            val_metrics.append(metrics)
            
            # Log metrics
            metrics_log.append([
                epoch + 1,
                train_loss,
                metrics['precision'],
                metrics['recall'], 
                metrics['f1'],
                metrics['auc']
            ])
            
            # Save best model based on F1
            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_model_state = model.state_dict().copy()
                
                # Save checkpoint
                checkpoint_path = results_dir / "best_gat_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_f1': best_f1,
                    'in_channels': in_channels,
                    'model_config': {
                        'hidden_channels': 64,
                        'out_channels': 1,
                        'heads': 8
                    }
                }, checkpoint_path)
                
                logger.info(f"New best model saved with F1: {best_f1:.4f}")
            
            # Log progress
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}: Loss={train_loss:.4f}, "
                          f"F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")
    
    # Save final metrics
    metrics_df = pd.DataFrame(metrics_log[1:], columns=metrics_log[0])
    metrics_df.to_csv(results_dir / "training_metrics.csv", index=False)
    
    # Load best model for final evaluation
    if best_model_state:
        model.load_state_dict(best_model_state)
        final_metrics = evaluate(model, data, split='test')
        logger.info(f"Final test metrics: {final_metrics}")
        
        # Save final results
        final_results = {
            'best_f1': best_f1,
            'final_metrics': final_metrics,
            'epochs_trained': epochs,
            'model_params': sum(p.numel() for p in model.parameters())
        }
        
        with open(results_dir / "final_results.json", 'w') as f:
            json.dump(final_results, f, indent=2)
    
    # Generate plots
    plt.figure(figsize=(12, 4))
    
    # Plot training loss
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # Plot F1 score
    plt.subplot(1, 2, 2)
    f1_scores = [m['f1'] for m in val_metrics]
    plt.plot(f1_scores)
    plt.title('Validation F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(results_dir / "training_curves.pdf", format='pdf')
    plt.close()
    
    logger.info(f"Training completed. Best F1: {best_f1:.4f}")
    logger.info(f"Results saved to {results_dir}")


if __name__ == "__main__":
    main()
