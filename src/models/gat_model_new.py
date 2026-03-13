"""Graph Attention Network for crime hotspot prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv, BatchNorm
from torch_geometric.data import HeteroData
from typing import Dict, Any
from loguru import logger

from ..config import Config


class CrimeGAT(torch.nn.Module):
    """
    Graph Attention Network for crime hotspot prediction.
    
    Uses HeteroConv wrapping GATConv for each edge type:
    - 3 GAT layers: input -> 64 hidden -> 32 hidden -> 1 output
    - BatchNorm after each layer
    - Dropout(0.3) for regularization
    - ELU activation
    """
    
    def __init__(self, in_channels: Dict[str, int], hidden_channels: int = 64, 
                 out_channels: int = 1, heads: int = 8):
        """
        Initialize CrimeGAT model.
        
        Args:
            in_channels: Dictionary mapping node types to input feature dimensions
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension (risk score)
            heads: Number of attention heads
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        
        # Layer 1: Input -> Hidden
        self.conv1 = HeteroConv({
            # Define GATConv for each edge type
            ('CrimeEvent', 'OCCURRED_AT', 'Location'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('CrimeEvent', 'OCCURRED_DURING', 'TimeSlot'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('CrimeEvent', 'OBSERVED_BY', 'Camera'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('CrimeEvent', 'TEMPORALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('CrimeEvent', 'SPATIALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('Location', 'CAMERA_COVERS', 'Camera'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
            ('Location', 'PREDICTED_HOTSPOT', 'CrimeHotspot'): 
                GATConv((-1, -1), hidden_channels, heads=heads, dropout=0.3, concat=True),
        }, aggr='sum')
        
        self.bn1 = BatchNorm(hidden_channels * heads)
        
        # Layer 2: Hidden -> Hidden (smaller)
        self.conv2 = HeteroConv({
            ('CrimeEvent', 'OCCURRED_AT', 'Location'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('CrimeEvent', 'OCCURRED_DURING', 'TimeSlot'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('CrimeEvent', 'OBSERVED_BY', 'Camera'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('CrimeEvent', 'TEMPORALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('CrimeEvent', 'SPATIALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('Location', 'CAMERA_COVERS', 'Camera'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
            ('Location', 'PREDICTED_HOTSPOT', 'CrimeHotspot'): 
                GATConv((-1, -1), hidden_channels//2, heads=heads//2, dropout=0.3, concat=True),
        }, aggr='sum')
        
        self.bn2 = BatchNorm((hidden_channels//2) * (heads//2))
        
        # Layer 3: Hidden -> Output
        self.conv3 = HeteroConv({
            ('CrimeEvent', 'OCCURRED_AT', 'Location'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('CrimeEvent', 'OCCURRED_DURING', 'TimeSlot'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('CrimeEvent', 'OBSERVED_BY', 'Camera'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('CrimeEvent', 'TEMPORALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('CrimeEvent', 'SPATIALLY_CLOSE', 'CrimeEvent'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('Location', 'CAMERA_COVERS', 'Camera'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
            ('Location', 'PREDICTED_HOTSPOT', 'CrimeHotspot'): 
                GATConv((-1, -1), out_channels, heads=1, dropout=0.3, concat=False),
        }, aggr='sum')
        
        self.bn3 = BatchNorm(out_channels)
        
        self.dropout = nn.Dropout(0.3)
        
        # Device
        self.device = Config.get_device()
        self.to(self.device)
    
    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GAT layers.
        
        Args:
            x_dict: Dictionary of node type -> node features
            edge_index_dict: Dictionary of edge type -> edge indices
            
        Returns:
            Dictionary of node type -> output tensor (risk scores for Location nodes)
        """
        # Layer 1
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.elu(x) for key, x in x_dict.items()}
        x_dict = {key: self.bn1(x) for key, x in x_dict.items()}
        x_dict = {key: self.dropout(x) for key, x in x_dict.items()}
        
        # Layer 2
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: F.elu(x) for key, x in x_dict.items()}
        x_dict = {key: self.bn2(x) for key, x in x_dict.items()}
        x_dict = {key: self.dropout(x) for key, x in x_dict.items()}
        
        # Layer 3
        x_dict = self.conv3(x_dict, edge_index_dict)
        x_dict = {key: F.elu(x) for key, x in x_dict.items()}
        x_dict = {key: self.bn3(x) for key, x in x_dict.items()}
        
        # Apply sigmoid to Location node outputs (risk score 0-1)
        if 'Location' in x_dict:
            x_dict['Location'] = torch.sigmoid(x_dict['Location'])
        
        return x_dict
    
    def predict_risk_scores(self, data: HeteroData) -> torch.Tensor:
        """
        Predict risk scores for all location nodes.
        
        Args:
            data: HeteroData object
            
        Returns:
            Risk scores tensor for Location nodes
        """
        self.eval()
        with torch.no_grad():
            x_dict = self(data.x_dict, data.edge_index_dict)
            return x_dict.get('Location', torch.tensor([]))
    
    def get_attention_weights(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Extract attention weights for interpretability.
        
        Args:
            data: HeteroData object
            
        Returns:
            Dictionary of edge type -> attention weights
        """
        self.eval()
        attention_weights = {}
        
        # This would require modifying the forward pass to return attention
        # For now, return empty dict
        return attention_weights
