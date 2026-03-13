"""Baseline models for crime prediction comparison."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
from loguru import logger
from datetime import datetime
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ..config import Config
from ..utils import Timer


class CrimeLSTM(nn.Module):
    """LSTM model for sequential crime prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, 
                 num_classes: int = 4, dropout: float = 0.3):
        """
        Initialize Crime LSTM model.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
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
    
    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through LSTM.
        
        Args:
            x: Input sequence [batch_size, seq_len, input_dim]
            lengths: Sequence lengths for packing
            
        Returns:
            Model outputs
        """
        # Pack sequences if lengths provided
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Unpack if needed
        if lengths is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        
        # Use last hidden state for prediction
        if lengths is not None:
            # Get last valid timestep for each sequence
            last_outputs = []
            for i, length in enumerate(lengths):
                last_outputs.append(lstm_out[i, length-1])
            final_output = torch.stack(last_outputs)
        else:
            final_output = lstm_out[:, -1, :]  # Last timestep
        
        # Classification
        class_logits = self.classifier(final_output)
        class_probs = F.softmax(class_logits, dim=-1)
        
        # Risk regression
        risk_score = self.risk_regressor(final_output)
        
        return {
            'class_logits': class_logits,
            'class_probs': class_probs,
            'risk_score': risk_score,
            'hidden_states': hidden,
            'sequence_outputs': lstm_out
        }


class VanillaGCN(nn.Module):
    """Vanilla Graph Convolutional Network for comparison."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 num_classes: int = 4, dropout: float = 0.3):
        """
        Initialize Vanilla GCN model.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of GCN layers
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # GCN layers
        from torch_geometric.nn import GCNConv
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Output layer
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Global pooling and classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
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
        Forward pass through GCN.
        
        Args:
            x: Node features
            edge_index: Edge indices
            batch: Batch indices
            
        Returns:
            Model outputs
        """
        # GCN layers
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=0.3, training=self.training)
        
        # Last conv layer
        x = self.convs[-1](x, edge_index)
        x = F.relu(x)
        
        # Global pooling
        from torch_geometric.nn import global_mean_pool
        if batch is not None:
            graph_embedding = global_mean_pool(x, batch)
        else:
            graph_embedding = x.mean(dim=0, keepdim=True)
        
        # Classification
        class_logits = self.classifier(graph_embedding)
        class_probs = F.softmax(class_logits, dim=-1)
        
        # Risk regression
        risk_score = self.risk_regressor(graph_embedding)
        
        return {
            'class_logits': class_logits,
            'class_probs': class_probs,
            'risk_score': risk_score,
            'node_embeddings': x,
            'graph_embedding': graph_embedding
        }


class SklearnBaseline:
    """Wrapper for sklearn baseline models."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize sklearn baseline model.
        
        Args:
            model_type: Type of model ('random_forest', 'xgboost', 'logistic', 'svm')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Initialize model based on type
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'xgboost':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        elif model_type == 'logistic':
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> bool:
        """
        Fit the model.
        
        Args:
            X: Training features
            y: Training labels
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Fit model
            self.model.fit(X_scaled, y)
            self.is_fitted = True
            
            logger.info(f"{self.model_type} model fitted successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error fitting {self.model_type} model: {e}")
            return False
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        if not self.is_fitted:
            logger.error("Model not fitted")
            return np.array([])
        
        try:
            X_scaled = self.scaler.transform(X)
            return self.model.predict(X_scaled)
            
        except Exception as e:
            logger.error(f"Error in {self.model_type} prediction: {e}")
            return np.array([])
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Make probability predictions.
        
        Args:
            X: Input features
            
        Returns:
            Class probabilities
        """
        if not self.is_fitted:
            logger.error("Model not fitted")
            return np.array([])
        
        try:
            X_scaled = self.scaler.transform(X)
            return self.model.predict_proba(X_scaled)
            
        except Exception as e:
            logger.error(f"Error in {self.model_type} probability prediction: {e}")
            return np.array([])
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Test features
            y: Test labels
            
        Returns:
            Evaluation metrics
        """
        if not self.is_fitted:
            logger.error("Model not fitted")
            return {}
        
        try:
            # Make predictions
            y_pred = self.predict(X)
            y_proba = self.predict_proba(X)
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y, y_pred),
                'precision': precision_score(y, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(y, y_pred, average='weighted', zero_division=0)
            }
            
            logger.info(f"{self.model_type} evaluation: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating {self.model_type} model: {e}")
            return {}


class BaselineTrainer:
    """Trainer for baseline models."""
    
    def __init__(self, model: nn.Module, model_type: str = 'lstm'):
        """
        Initialize baseline trainer.
        
        Args:
            model: Model instance
            model_type: Type of model ('lstm', 'gcn')
        """
        self.model = model
        self.model_type = model_type
        self.device = Config.get_device()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=Config.MODEL_SETTINGS["learning_rate"],
            weight_decay=1e-4
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
    
    def train_epoch(self, train_loader, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            # Move batch to device
            if self.model_type == 'lstm':
                # LSTM expects (x, lengths, y, risk_score)
                x, lengths, y, risk_score = batch
                x = x.to(self.device)
                lengths = lengths.to(self.device)
                y = y.to(self.device)
                risk_score = risk_score.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(x, lengths)
            else:
                # GCN expects PyTorch Geometric batch
                batch = batch.to(self.device)
                outputs = self.model(batch.x, batch.edge_index, batch.batch)
                y = batch.y
                risk_score = batch.risk_score
            
            # Calculate loss
            class_loss = self.criterion(outputs['class_logits'], y)
            risk_loss = F.mse_loss(outputs['risk_score'].squeeze(), risk_score.float())
            total_batch_loss = class_loss + 0.3 * risk_loss
            
            # Backward pass
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += total_batch_loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.train_losses.append(avg_loss)
        
        logger.info(f"Epoch {epoch} - {self.model_type} Train Loss: {avg_loss:.4f}")
        return avg_loss
    
    def validate_epoch(self, val_loader, epoch: int) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                if self.model_type == 'lstm':
                    x, lengths, y, risk_score = batch
                    x = x.to(self.device)
                    lengths = lengths.to(self.device)
                    y = y.to(self.device)
                    risk_score = risk_score.to(self.device)
                    
                    outputs = self.model(x, lengths)
                else:
                    batch = batch.to(self.device)
                    outputs = self.model(batch.x, batch.edge_index, batch.batch)
                    y = batch.y
                    risk_score = batch.risk_score
                
                # Calculate loss
                class_loss = self.criterion(outputs['class_logits'], y)
                risk_loss = F.mse_loss(outputs['risk_score'].squeeze(), risk_score.float())
                total_batch_loss = class_loss + 0.3 * risk_loss
                
                total_loss += total_batch_loss.item()
                num_batches += 1
                
                # Store predictions
                all_predictions.append(outputs['class_probs'].cpu())
                all_targets.append(y.cpu())
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.val_losses.append(avg_loss)
        
        # Calculate accuracy
        if all_predictions and all_targets:
            all_predictions = torch.cat(all_predictions, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            accuracy = (all_predictions.argmax(dim=1) == all_targets).float().mean().item()
            logger.info(f"Epoch {epoch} - {self.model_type} Val Loss: {avg_loss:.4f}, Val Acc: {accuracy:.4f}")
        else:
            logger.info(f"Epoch {epoch} - {self.model_type} Val Loss: {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.best_model_state = self.model.state_dict().copy()
            logger.info(f"New best {self.model_type} model saved with val loss: {avg_loss:.4f}")
        
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs: int = 100) -> Dict[str, Any]:
        """Train the baseline model."""
        logger.info(f"Starting {self.model_type} training for {epochs} epochs")
        
        with Timer(f"{self.model_type} Training"):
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
            logger.info(f"Loaded best {self.model_type} model state")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'epochs_trained': len(self.train_losses)
        }


class BaselineComparator:
    """Compare performance of different baseline models."""
    
    def __init__(self):
        """Initialize baseline comparator."""
        self.models = {}
        self.results = {}
        self.risk_levels = ['low', 'medium', 'high', 'critical']
    
    def add_model(self, name: str, model: Any) -> None:
        """
        Add a model to compare.
        
        Args:
            name: Model name
            model: Model instance
        """
        self.models[name] = model
        logger.info(f"Added model {name} for comparison")
    
    def train_all_models(self, train_data, val_data) -> Dict[str, Any]:
        """
        Train all models.
        
        Args:
            train_data: Training data
            val_data: Validation data
            
        Returns:
            Training results
        """
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training model: {name}")
            
            try:
                if isinstance(model, SklearnBaseline):
                    # Sklearn model
                    X_train, y_train = train_data
                    X_val, y_val = val_data
                    
                    success = model.fit(X_train, y_train)
                    if success:
                        metrics = model.evaluate(X_val, y_val)
                        results[name] = metrics
                    else:
                        results[name] = {'error': 'Training failed'}
                        
                elif isinstance(model, (CrimeLSTM, VanillaGCN)):
                    # PyTorch model
                    trainer = BaselineTrainer(model, name.lower())
                    train_results = trainer.train(train_data, val_data)
                    results[name] = train_results
                    
                else:
                    results[name] = {'error': 'Unknown model type'}
                    
            except Exception as e:
                logger.error(f"Error training model {name}: {e}")
                results[name] = {'error': str(e)}
        
        self.results = results
        return results
    
    def compare_models(self) -> Dict[str, Any]:
        """
        Compare model performance.
        
        Returns:
            Comparison results
        """
        if not self.results:
            logger.warning("No results to compare")
            return {}
        
        comparison = {
            'model_ranking': [],
            'best_accuracy': None,
            'best_loss': None,
            'detailed_results': self.results
        }
        
        # Extract metrics for ranking
        model_metrics = {}
        for name, result in self.results.items():
            if 'error' not in result:
                if 'accuracy' in result:
                    model_metrics[name] = {'accuracy': result['accuracy'], 'loss': None}
                elif 'best_val_loss' in result:
                    model_metrics[name] = {'accuracy': None, 'loss': result['best_val_loss']}
        
        # Rank by accuracy
        accuracy_ranking = sorted(
            [(name, metrics['accuracy']) for name, metrics in model_metrics.items() 
             if metrics['accuracy'] is not None],
            key=lambda x: x[1], reverse=True
        )
        
        # Rank by loss
        loss_ranking = sorted(
            [(name, metrics['loss']) for name, metrics in model_metrics.items() 
             if metrics['loss'] is not None],
            key=lambda x: x[1]
        )
        
        comparison['model_ranking'] = {
            'by_accuracy': accuracy_ranking,
            'by_loss': loss_ranking
        }
        
        if accuracy_ranking:
            comparison['best_accuracy'] = accuracy_ranking[0]
        
        if loss_ranking:
            comparison['best_loss'] = loss_ranking[0]
        
        logger.info(f"Model comparison completed. Best accuracy: {comparison.get('best_accuracy')}")
        
        return comparison
