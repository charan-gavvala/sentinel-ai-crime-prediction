"""Temporal Graph Network (TGN) model for dynamic crime prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
from loguru import logger
from datetime import datetime, timedelta

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter
from torch_geometric.data import Data, Batch
from torch_geometric.nn import global_mean_pool

from ..config import Config
from ..utils import Timer


class TemporalEdgeEmbedding(nn.Module):
    """Embedding module for temporal edges."""
    
    def __init__(self, edge_dim: int, time_dim: int, hidden_dim: int):
        """
        Initialize temporal edge embedding.
        
        Args:
            edge_dim: Edge feature dimension
            time_dim: Time feature dimension
            hidden_dim: Hidden dimension
        """
        super().__init__()
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.time_encoder = nn.Linear(time_dim, hidden_dim)
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, edge_features: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
        """
        Encode edge and time features.
        
        Args:
            edge_features: Edge features [num_edges, edge_dim]
            time_features: Time features [num_edges, time_dim]
            
        Returns:
            Combined edge-time embeddings
        """
        edge_emb = self.edge_encoder(edge_features)
        time_emb = self.time_encoder(time_features)
        
        combined = torch.cat([edge_emb, time_emb], dim=-1)
        return self.fusion_layer(combined)


class TGNMessagePassing(MessagePassing):
    """Temporal Graph Network message passing layer."""
    
    def __init__(self, node_dim: int, edge_dim: int, time_dim: int, hidden_dim: int):
        """
        Initialize TGN message passing.
        
        Args:
            node_dim: Node feature dimension
            edge_dim: Edge feature dimension
            time_dim: Time feature dimension
            hidden_dim: Hidden dimension
        """
        super().__init__(aggr='add')
        
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        
        # Message function
        self.message_net = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Update function
        self.update_net = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
        
        # Time decay function
        self.time_decay = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: torch.Tensor, edge_time: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through TGN message passing.
        
        Args:
            x: Node features
            edge_index: Edge indices
            edge_attr: Edge features
            edge_time: Edge timestamps
            
        Returns:
            Updated node features
        """
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_time=edge_time)
    
    def message(self, x_j: torch.Tensor, x_i: torch.Tensor, edge_attr: torch.Tensor, 
                edge_time: torch.Tensor, index: torch.Tensor, ptr: Optional[Tensor] = None, 
                size_i: Optional[int] = None) -> torch.Tensor:
        """
        Compute messages between nodes.
        
        Args:
            x_j: Source node features
            x_i: Target node features
            edge_attr: Edge features
            edge_time: Edge timestamps
            index: Edge indices
            ptr: Pointer for batch processing
            size_i: Size of target nodes
            
        Returns:
            Messages
        """
        # Combine node and edge features
        message_input = torch.cat([x_i, x_j, edge_attr, edge_time], dim=-1)
        message = self.message_net(message_input)
        
        # Apply time decay
        current_time = torch.full_like(edge_time, fill_value=0.0)  # Normalize to current time
        time_diff = torch.abs(current_time - edge_time).unsqueeze(-1)
        decay_weight = self.time_decay(time_diff)
        
        return message * decay_weight
    
    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Update node features based on aggregated messages.
        
        Args:
            aggr_out: Aggregated messages
            x: Original node features
            
        Returns:
            Updated node features
        """
        update_input = torch.cat([x, aggr_out], dim=-1)
        update = self.update_net(update_input)
        return x + update


class TemporalMemory(nn.Module):
    """Memory module for storing temporal node states."""
    
    def __init__(self, node_dim: int, memory_dim: int, max_memory_size: int = 1000):
        """
        Initialize temporal memory.
        
        Args:
            node_dim: Node feature dimension
            memory_dim: Memory dimension
            max_memory_size: Maximum number of stored states
        """
        super().__init__()
        self.node_dim = node_dim
        self.memory_dim = memory_dim
        self.max_memory_size = max_memory_size
        
        # Memory banks
        self.node_memory = nn.ParameterDict()
        self.time_memory = nn.ParameterDict()
        
        # Memory update network
        self.memory_update = nn.Sequential(
            nn.Linear(node_dim + memory_dim, memory_dim),
            nn.ReLU(),
            nn.Linear(memory_dim, memory_dim)
        )
        
        # Time encoding
        self.time_encoder = nn.Linear(1, memory_dim)
        
    def get_memory(self, node_ids: List[str]) -> torch.Tensor:
        """
        Get memory states for nodes.
        
        Args:
            node_ids: List of node identifiers
            
        Returns:
            Memory states tensor
        """
        memories = []
        for node_id in node_ids:
            if node_id in self.node_memory:
                memories.append(self.node_memory[node_id])
            else:
                # Initialize with zeros if not in memory
                memories.append(torch.zeros(self.memory_dim, device=self.device))
        
        return torch.stack(memories)
    
    def update_memory(self, node_ids: List[str], node_features: torch.Tensor, 
                     timestamps: torch.Tensor) -> None:
        """
        Update memory states for nodes.
        
        Args:
            node_ids: List of node identifiers
            node_features: Current node features
            timestamps: Current timestamps
        """
        for i, node_id in enumerate(node_ids):
            # Get current memory
            if node_id in self.node_memory:
                current_memory = self.node_memory[node_id]
            else:
                current_memory = torch.zeros(self.memory_dim, device=self.device)
            
            # Encode time
            time_emb = self.time_encoder(timestamps[i:i+1])
            
            # Update memory
            memory_input = torch.cat([node_features[i:i+1], current_memory, time_emb], dim=-1)
            new_memory = self.memory_update(memory_input)
            
            # Store in memory
            self.node_memory[node_id] = new_memory.squeeze(0)
            self.time_memory[node_id] = timestamps[i]
            
            # Limit memory size
            if len(self.node_memory) > self.max_memory_size:
                # Remove oldest entry
                oldest_node = min(self.time_memory.keys(), 
                                key=lambda k: self.time_memory[k])
                del self.node_memory[oldest_node]
                del self.time_memory[oldest_node]


class CrimeTGN(nn.Module):
    """Temporal Graph Network for crime prediction."""
    
    def __init__(self,
                 node_dim: int,
                 edge_dim: int,
                 time_dim: int,
                 hidden_dim: int = 256,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 num_classes: int = 4,
                 memory_dim: int = 128,
                 dropout: float = 0.3):
        """
        Initialize Crime TGN model.
        
        Args:
            node_dim: Node feature dimension
            edge_dim: Edge feature dimension
            time_dim: Time feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of TGN layers
            num_heads: Number of attention heads
            num_classes: Number of output classes
            memory_dim: Memory dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout = dropout
        
        # Input projections
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.time_proj = nn.Linear(time_dim, hidden_dim)
        
        # TGN layers
        self.tgn_layers = nn.ModuleList()
        for i in range(num_layers):
            self.tgn_layers.append(
                TGNMessagePassing(hidden_dim, hidden_dim, hidden_dim, hidden_dim)
            )
        
        # Temporal memory
        self.memory = TemporalMemory(hidden_dim, memory_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Risk regression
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
                edge_attr: torch.Tensor, edge_time: torch.Tensor,
                node_ids: Optional[List[str]] = None,
                batch: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through TGN model.
        
        Args:
            x: Node features
            edge_index: Edge indices
            edge_attr: Edge features
            edge_time: Edge timestamps
            node_ids: Node identifiers for memory
            batch: Batch indices
            
        Returns:
            Model outputs
        """
        # Input projections
        x = self.node_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        edge_time = self.time_proj(edge_time)
        
        # Apply dropout
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # TGN layers
        for tgn_layer in self.tgn_layers:
            x = tgn_layer(x, edge_index, edge_attr, edge_time)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Update memory if node IDs provided
        if node_ids is not None:
            current_time = torch.zeros(len(node_ids), 1, device=self.device)
            self.memory.update_memory(node_ids, x, current_time.squeeze(-1))
        
        # Self-attention on node embeddings
        x_reshaped = x.unsqueeze(0)  # Add batch dimension for attention
        attn_out, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        x = attn_out.squeeze(0)  # Remove batch dimension
        
        # Global pooling
        if batch is not None:
            graph_embedding = global_mean_pool(x, batch)
        else:
            graph_embedding = x.mean(dim=0, keepdim=True)
        
        # Classification and regression
        class_logits = self.classifier(graph_embedding)
        class_probs = F.softmax(class_logits, dim=-1)
        risk_score = self.risk_regressor(graph_embedding)
        
        return {
            'class_logits': class_logits,
            'class_probs': class_probs,
            'risk_score': risk_score,
            'node_embeddings': x,
            'graph_embedding': graph_embedding
        }


class TGNTrainer:
    """Trainer for TGN model."""
    
    def __init__(self, model: CrimeTGN):
        """
        Initialize TGN trainer.
        
        Args:
            model: TGN model instance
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
            outputs = self.model(
                batch.x, batch.edge_index, batch.edge_attr, 
                batch.edge_time, batch.node_ids, batch.batch
            )
            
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
        
        logger.info(f"Epoch {epoch} - TGN Train Loss: {avg_loss:.4f}")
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
                outputs = self.model(
                    batch.x, batch.edge_index, batch.edge_attr,
                    batch.edge_time, batch.node_ids, batch.batch
                )
                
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
            logger.info(f"Epoch {epoch} - TGN Val Loss: {avg_loss:.4f}, Val Acc: {accuracy:.4f}")
        else:
            logger.info(f"Epoch {epoch} - TGN Val Loss: {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.best_model_state = self.model.state_dict().copy()
            logger.info(f"New best TGN model saved with val loss: {avg_loss:.4f}")
        
        # Update scheduler
        self.scheduler.step(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs: int = 100) -> Dict[str, Any]:
        """
        Train the TGN model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        logger.info(f"Starting TGN training for {epochs} epochs")
        
        with Timer("TGN Training"):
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
            logger.info("Loaded best TGN model state")
        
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
                    'node_dim': self.model.node_dim,
                    'edge_dim': self.model.edge_dim,
                    'time_dim': self.model.time_dim,
                    'hidden_dim': self.model.hidden_dim,
                    'num_layers': self.model.num_layers,
                    'num_heads': self.model.num_heads,
                    'num_classes': self.model.num_classes,
                    'dropout': self.model.dropout
                }
            }, filepath)
            
            logger.info(f"TGN model saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving TGN model: {e}")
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
            
            logger.info(f"TGN model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading TGN model: {e}")
            return False


class TGNPredictor:
    """Predictor using trained TGN model."""
    
    def __init__(self, model: CrimeTGN):
        """
        Initialize TGN predictor.
        
        Args:
            model: Trained TGN model
        """
        self.model = model
        self.device = model.device
        self.model.eval()
        
        # Risk level mapping
        self.risk_levels = ['low', 'medium', 'high', 'critical']
    
    def predict(self, graph_data: Data) -> Dict[str, Any]:
        """
        Make predictions on temporal graph data.
        
        Args:
            graph_data: PyTorch Geometric Data object with temporal information
            
        Returns:
            Prediction results
        """
        try:
            # Move to device
            graph_data = graph_data.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    graph_data.x, graph_data.edge_index,
                    graph_data.edge_attr, graph_data.edge_time,
                    getattr(graph_data, 'node_ids', None)
                )
                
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
                    'graph_embedding': outputs['graph_embedding'].cpu().numpy(),
                    'temporal_patterns': self._analyze_temporal_patterns(outputs)
                }
                
        except Exception as e:
            logger.error(f"Error in TGN prediction: {e}")
            return {}
    
    def _analyze_temporal_patterns(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze temporal patterns in the predictions."""
        try:
            node_embeddings = outputs['node_embeddings']
            
            # Calculate temporal variance
            temporal_variance = torch.var(node_embeddings, dim=0).mean().item()
            
            # Identify temporal clusters
            from sklearn.cluster import KMeans
            embeddings_np = node_embeddings.cpu().numpy()
            
            if len(embeddings_np) > 2:
                kmeans = KMeans(n_clusters=min(3, len(embeddings_np)), random_state=42)
                clusters = kmeans.fit_predict(embeddings_np)
                
                return {
                    'temporal_variance': temporal_variance,
                    'temporal_clusters': clusters.tolist(),
                    'cluster_centers': kmeans.cluster_centers_.tolist()
                }
            
            return {'temporal_variance': temporal_variance}
            
        except Exception as e:
            logger.error(f"Error analyzing temporal patterns: {e}")
            return {}
