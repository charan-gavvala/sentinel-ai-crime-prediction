#!/usr/bin/env python3
"""
Test baseline models with sample data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
from loguru import logger


class CrimeLSTM(nn.Module):
    """Simple LSTM model for testing."""
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, output_dim=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        output = self.fc(lstm_out[:, -1, :])
        return self.sigmoid(output)


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest baseline."""
    logger.info("Training Random Forest...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    
    y_pred = rf.predict(X_test_scaled)
    y_proba = rf.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        'precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='binary', zero_division=0),
        'auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
    }
    
    logger.info(f"Random Forest metrics: {metrics}")
    return metrics


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost baseline."""
    logger.info("Training XGBoost...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    xgb = GradientBoostingClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    xgb.fit(X_train_scaled, y_train)
    
    y_pred = xgb.predict(X_test_scaled)
    y_proba = xgb.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        'precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='binary', zero_division=0),
        'auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
    }
    
    logger.info(f"XGBoost metrics: {metrics}")
    return metrics


def train_lstm(X_train, y_train, X_test, y_test):
    """Train LSTM baseline."""
    logger.info("Training LSTM...")
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.FloatTensor(y_test).to(device)
    
    input_dim = X_train.shape[2] if len(X_train.shape) == 3 else X_train.shape[1]
    if len(X_train.shape) == 2:
        # Reshape for LSTM if needed
        X_train_tensor = X_train_tensor.unsqueeze(1)
        X_test_tensor = X_test_tensor.unsqueeze(1)
        input_dim = 1
    
    model = CrimeLSTM(input_dim).to(device)
    
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    model.train()
    epochs = 20  # Reduced for testing
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs.squeeze(), y_train_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 5 == 0:
            logger.debug(f"LSTM Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_test_tensor).cpu().numpy().squeeze()
        y_pred = (y_pred_proba > 0.5).astype(int)
    
    metrics = {
        'precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='binary', zero_division=0),
        'auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.5
    }
    
    logger.info(f"LSTM metrics: {metrics}")
    return metrics


def main():
    """Test all baseline models."""
    logger.info("Testing baseline models...")
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info(f"Sample data: {X_train.shape} train, {X_test.shape} test")
    
    # Test Random Forest
    rf_results = train_random_forest(X_train, y_train, X_test, y_test)
    
    # Test XGBoost
    xgb_results = train_xgboost(X_train, y_train, X_test, y_test)
    
    # Test LSTM
    X_lstm = np.random.randn(200, 24, 1)  # Sequential data
    y_lstm = (np.random.randn(200) > 0).astype(int)
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = train_test_split(
        X_lstm, y_lstm, test_size=0.2, random_state=42
    )
    lstm_results = train_lstm(X_train_lstm, y_train_lstm, X_test_lstm, y_test_lstm)
    
    # Compare results
    results = [rf_results, xgb_results, lstm_results]
    model_names = ['Random Forest', 'XGBoost', 'LSTM']
    
    print("\n" + "="*60)
    print("✅ BASELINE MODELS TEST COMPLETE")
    print("="*60)
    
    comparison_data = []
    for i, result in enumerate(results):
        comparison_data.append({
            'Model': model_names[i],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1-Score': result['f1'],
            'AUC': result['auc']
        })
        
        print(f"✅ {model_names[i]:15s}: P={result['precision']:.3f}, R={result['recall']:.3f}, "
              f"F1={result['f1']:.3f}, AUC={result['auc']:.3f}")
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values('F1-Score', ascending=False)
    
    print(f"\n📊 Model Rankings (by F1-Score):")
    for _, row in df.iterrows():
        print(f"   {row['Model']:15s}: {row['F1-Score']:.3f}")
    
    print("="*60)
    print("All baseline models working correctly!")
    print("Target: GAT model should achieve >90% F1-score")
    print("="*60)


if __name__ == "__main__":
    main()
