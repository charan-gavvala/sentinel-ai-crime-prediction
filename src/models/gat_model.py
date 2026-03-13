"""Graph Attention Network (GAT) model for crime prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
from loguru import logger
from datetime import datetime

from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_adj, dense_to_sparse

from ..config import Config
from ..utils import Timer


class GATLayer(nn.Module):
    """Single Graph Attention Network layer."""
    
    def __init__(self, in_channels: int, out_channels: int, heads: int = 8, dropout: float = 0.6):
        """
        Initialize GAT layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.gat_conv = GATConv(in_channels, out_channels, heads=heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GAT layer.
        
        Args:
            x: Node features
            edge_index: Edge indices
            
        Returns:
            Updated node features
        """
        x = self.gat_conv(x, edge_index)
        x = self.dropout(x)
        return F.elu(x)


class CrimeGAT(nn.Module):
    """Graph Attention Network for crime prediction."""
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 num_heads: int = 8,
                 num_classes: int = 4,
                 dropout: float = 0.6):
        """
        Initialize Crime GAT model.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of GAT layers
            num_heads: Number of attention heads
            num_classes: Number of output classes (crime risk levels)
            dropout: Dropout rate
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.dropout = dropout
        
        # Input projection layer
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            out_dim = hidden_dim if i < num_layers - 1 else hidden_dim
            heads = num_heads if i < num_layers - 1 else 1
            
            self.gat_layers.append(GATLayer(in_dim, out_dim, heads, dropout))
            self.layer_norms.append(nn.LayerNorm(out_dim * heads))
        
        # Output layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Auxiliary regression head for risk score
        self.risk_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.device = Config.get_device()
        self.to(self.device)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                batch: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GAT model.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch indices for graph batching
            
        Returns:
            Dictionary with predictions
        """
        # Input projection
        x = self.input_proj(x)
        x = F.elu(x)
        
        # GAT layers
        for i, (gat_layer, layer_norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            residual = x
            x = gat_layer(x, edge_index)
            x = layer_norm(x)
            x = F.elu(x)
            
            # Residual connection
            if i > 0:
                if x.size(-1) != residual.size(-1):
                    residual = residual.repeat(1, x.size(-1) // residual.size(-1))
                x = x + residual
        
        # Global pooling for graph-level prediction
        if batch is not None:
            # Multiple graphs in batch
            graph_embedding = global_mean_pool(x, batch)
        else:
            # Single graph
            graph_embedding = x.mean(dim=0, keepdim=True)
        
        # Classification
        class_logits = self.classifier(graph_embedding)
        class_probs = F.softmax(class_logits, dim=-1)
        
        # Risk score regression
        risk_score = self.risk_regressor(graph_embedding)
        
        return {
            'class_logits': class_logits,
            'class_probs': class_probs,
            'risk_score': risk_score,
            'node_embeddings': x,
            'graph_embedding': graph_embedding
        }
    
    def get_attention_weights(self, x: torch.Tensor, edge_index: torch.Tensor) -> List[torch.Tensor]:
        """
        Get attention weights from all GAT layers.
        
        Args:
            x: Node features
            edge_index: Edge indices
            
        Returns:
            List of attention weight tensors
        """
        attention_weights = []
        
        # Input projection
        x = self.input_proj(x)
        x = F.elu(x)
        
        # Get attention from each layer
        for gat_layer in self.gat_layers:
            # Set layer to eval mode to get attention
            gat_layer.gat_conv.eval()
            with torch.no_grad():
                _, attn = gat_layer.gat_conv(x, edge_index, return_attention_weights=True)
                attention_weights.append(attn)
            x = gat_layer(x, edge_index)
        
        return attention_weights


class GATTrainer:
    """Trainer for GAT model."""
    
    def __init__(self, model: CrimeGAT):
        """
        Initialize GAT trainer.
        
        Args:
            model: GAT model instance
        """
        self.model = model
        self.device = model.device
        self.criterion_class = nn.CrossEntropyLoss()
        self.criterion_reg = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=Config.MODEL_SETTINGS["learning_rate"],
            weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
    def train_epoch(self, train_loader, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            # Move batch to device
            batch = batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch.x, batch.edge_index, batch.batch)
            
            # Calculate losses
            class_loss = self.criterion_class(outputs['class_logits'], batch.y)
            risk_loss = self.criterion_reg(outputs['risk_score'].squeeze(), batch.risk_score.float())
            
            # Combined loss
            total_batch_loss = class_loss + 0.3 * risk_loss
            
            # Backward pass
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += total_batch_loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.train_losses.append(avg_loss)
        
        logger.info(f"Epoch {epoch} - Train Loss: {avg_loss:.4f}")
        return avg_loss
    
    def validate_epoch(self, val_loader, epoch: int) -> float:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                batch = batch.to(self.device)
                
                # Forward pass
                outputs = self.model(batch.x, batch.edge_index, batch.batch)
                
                # Calculate losses
                class_loss = self.criterion_class(outputs['class_logits'], batch.y)
                risk_loss = self.criterion_reg(outputs['risk_score'].squeeze(), batch.risk_score.float())
                
                # Combined loss
                total_batch_loss = class_loss + 0.3 * risk_loss
                
                total_loss += total_batch_loss.item()
                num_batches += 1
                
                # Store predictions for metrics
                all_predictions.append(outputs['class_probs'].cpu())
                all_targets.append(batch.y.cpu())
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.val_losses.append(avg_loss)
        
        # Calculate accuracy
        if all_predictions and all_targets:
            all_predictions = torch.cat(all_predictions, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            accuracy = (all_predictions.argmax(dim=1) == all_targets).float().mean().item()
            logger.info(f"Epoch {epoch} - Val Loss: {avg_loss:.4f}, Val Acc: {accuracy:.4f}")
        else:
            logger.info(f"Epoch {epoch} - Val Loss: {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.best_model_state = self.model.state_dict().copy()
            logger.info(f"New best model saved with val loss: {avg_loss:.4f}")
        
        # Update scheduler
        self.scheduler.step(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs: int = 100) -> Dict[str, Any]:
        """
        Train the GAT model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        logger.info(f"Starting GAT training for {epochs} epochs")
        
        with Timer("GAT Training"):
            for epoch in range(epochs):
                # Train
                train_loss = self.train_epoch(train_loader, epoch)
                
                # Validate
                val_loss = self.validate_epoch(val_loader, epoch)
                
                # Early stopping
                if len(self.val_losses) >= 20:
                    recent_losses = self.val_losses[-20:]
                    if all(loss > self.best_val_loss + 0.01 for loss in recent_losses):
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Loaded best model state")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'epochs_trained': len(self.train_losses)
        }
    
    def save_model(self, filepath: str) -> bool:
        """
        Save the trained model.
        
        Args:
            filepath: Path to save the model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
                'model_config': {
                    'input_dim': self.model.input_dim,
                    'hidden_dim': self.model.hidden_dim,
                    'num_layers': self.model.num_layers,
                    'num_heads': self.model.num_heads,
                    'num_classes': self.model.num_classes,
                    'dropout': self.model.dropout
                }
            }, filepath)
            
            logger.info(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """
        Load a trained model.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.train_losses = checkpoint.get('train_losses', [])
            self.val_losses = checkpoint.get('val_losses', [])
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            
            logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False


class GATPredictor:
    """Predictor using trained GAT model."""
    
    def __init__(self, model: CrimeGAT):
        """
        Initialize GAT predictor.
        
        Args:
            model: Trained GAT model
        """
        self.model = model
        self.device = model.device
        self.model.eval()
        
        # Risk level mapping
        self.risk_levels = ['low', 'medium', 'high', 'critical']
    
    def predict(self, graph_data: Data) -> Dict[str, Any]:
        """
        Make predictions on graph data.
        
        Args:
            graph_data: PyTorch Geometric Data object
            
        Returns:
            Prediction results
        """
        try:
            # Move to device
            graph_data = graph_data.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(graph_data.x, graph_data.edge_index)
                
                # Get predictions
                class_probs = outputs['class_probs'].cpu().numpy()
                risk_score = outputs['risk_score'].cpu().numpy()
                
                # Get predicted class
                predicted_class_idx = class_probs.argmax(axis=1)
                predicted_risk_level = [self.risk_levels[idx] for idx in predicted_class_idx]
                
                # Get confidence
                confidence = class_probs.max(axis=1)
                
                return {
                    'predicted_risk_level': predicted_risk_level,
                    'confidence': confidence.tolist(),
                    'risk_score': risk_score.tolist(),
                    'class_probabilities': class_probs.tolist(),
                    'node_embeddings': outputs['node_embeddings'].cpu().numpy(),
                    'graph_embedding': outputs['graph_embedding'].cpu().numpy()
                }
                
        except Exception as e:
            logger.error(f"Error in GAT prediction: {e}")
            return {}
    
    def predict_batch(self, graph_batch: Batch) -> List[Dict[str, Any]]:
        """
        Make predictions on a batch of graphs.
        
        Args:
            graph_batch: Batch of PyTorch Geometric Data objects
            
        Returns:
            List of prediction results
        """
        try:
            # Move to device
            graph_batch = graph_batch.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(graph_batch.x, graph_batch.edge_index, graph_batch.batch)
                
                # Get batch size
                batch_size = graph_batch.batch.max().item() + 1
                
                results = []
                for i in range(batch_size):
                    # Get predictions for graph i
                    class_probs = outputs['class_probs'][i].cpu().numpy()
                    risk_score = outputs['risk_score'][i].cpu().numpy()
                    
                    # Get predicted class
                    predicted_class_idx = class_probs.argmax()
                    predicted_risk_level = self.risk_levels[predicted_class_idx]
                    
                    # Get confidence
                    confidence = class_probs.max()
                    
                    results.append({
                        'predicted_risk_level': predicted_risk_level,
                        'confidence': float(confidence),
                        'risk_score': float(risk_score),
                        'class_probabilities': class_probs.tolist(),
                        'graph_embedding': outputs['graph_embedding'][i].cpu().numpy()
                    })
                
                return results
                
        except Exception as e:
            logger.error(f"Error in batch GAT prediction: {e}")
            return []
    
    def explain_prediction(self, graph_data: Data) -> Dict[str, Any]:
        """
        Explain prediction using attention weights.
        
        Args:
            graph_data: PyTorch Geometric Data object
            
        Returns:
            Explanation results
        """
        try:
            # Get attention weights
            attention_weights = self.model.get_attention_weights(
                graph_data.x.to(self.device), 
                graph_data.edge_index.to(self.device)
            )
            
            # Average attention across layers
            if attention_weights:
                avg_attention = torch.mean(torch.stack(attention_weights), dim=0)
                edge_attention = avg_attention[1].cpu().numpy()  # Get attention weights
                
                # Find most important edges
                important_edges_idx = edge_attention.argsort()[-10:][::-1]
                important_edges = graph_data.edge_index[:, important_edges_idx].cpu().numpy()
                important_attention = edge_attention[important_edges_idx]
                
                return {
                    'important_edges': important_edges.tolist(),
                    'edge_attention_scores': important_attention.tolist(),
                    'attention_weights': [attn.cpu().numpy() for attn in attention_weights]
                }
            
            return {}
            
        except Exception as e:
            logger.error(f"Error in GAT explanation: {e}")
            return {}
