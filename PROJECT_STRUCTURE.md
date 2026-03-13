# Project Structure

## 📁 Final Project Directory Structure

```
final_project/
├── 📁 src/                          # Main source code
│   ├── 📁 api/                     # FastAPI REST API
│   ├── 📁 camera/                  # Camera processing modules
│   ├── 📁 dashboard/                # Streamlit dashboard
│   │   └── 📄 app.py              # Main SENTINEL AI dashboard
│   ├── 📁 graph/                   # Graph database modules
│   ├── 📁 models/                  # ML models (GAT, baselines)
│   ├── 📁 pipeline/                # Data processing pipeline
│   ├── 📄 config.py                # Configuration settings
│   └── 📄 utils.py                # Utility functions
├── 📁 data/                         # Data storage
│   ├── 📁 raw/                     # Raw datasets
│   ├── 📁 processed/               # Processed data
│   └── 📁 models/                  # Trained models
├── 📁 scripts/                      # Utility scripts
│   ├── 📄 generate_mock_data.py   # Mock data generation
│   ├── 📄 populate_neo4j.py      # Neo4j population
│   └── 📄 train_gat.py           # GAT model training
├── 📁 tests/                        # Test files
│   ├── 📄 test_camera.py          # Camera pipeline tests
│   ├── 📄 test_mock_data.py       # Mock data tests
│   ├── 📄 test_models.py          # Model tests
│   └── 📄 test_preprocessing.py   # Preprocessing tests
├── 📁 notebooks/                    # Jupyter notebooks
│   └── 📄 01_eda.ipynb         # Exploratory data analysis
├── 📁 logs/                         # Application logs
├── 📄 requirements.txt              # Python dependencies
├── 📄 docker-compose.yml           # Docker configuration
├── 📄 main.py                     # Application entry point
├── 📄 README.md                   # Project documentation
├── 📄 SYSTEM_STATUS.md            # System status documentation
└── 📄 TEST_SUMMARY.md             # Test results summary
```

## 🎯 Main Components

### 🛡️ SENTINEL AI Dashboard
- **Location**: `src/dashboard/app.py`
- **Description**: Main Streamlit dashboard with cyberpunk intelligence terminal aesthetic
- **Features**: 
  - Real-time crime monitoring
  - Predictive analytics
  - Interactive maps
  - Model performance metrics

### 🤖 Machine Learning Models
- **GAT Model**: Graph Attention Network for crime prediction
- **Baseline Models**: Random Forest, XGBoost, LSTM for comparison

### 📊 Data Pipeline
- **Preprocessing**: Chicago crime data cleaning and feature engineering
- **Mock Data**: Realistic synthetic data for testing
- **Neo4j**: Graph database for spatial-temporal relationships

### 🌐 API Layer
- **FastAPI**: RESTful API for real-time predictions
- **WebSocket**: Real-time event streaming
- **Endpoints**: Health checks, predictions, model management

## 🚀 How to Run

### Start Dashboard
```bash
conda activate crime-pred
streamlit run src/dashboard/app.py
```

### Start API Server
```bash
conda activate crime-pred
python main.py
```

### Generate Mock Data
```bash
conda activate crime-pred
python scripts/generate_mock_data.py
```

## 📋 Removed Files
The following duplicate/unnecessary files have been cleaned up:
- `src/dashboard/sentinel_clean.py` ❌
- `src/dashboard/sentinel_fixed.py` ❌  
- `src/dashboard/sentinel_simple.py` ❌
- `src/dashboard/streamlit_app.py` ❌
- `dashboard_app.py` (root) ❌
- `professional_dashboard.py` (root) ❌

## 📁 Organized Files
- Test files moved to `tests/` directory
- Scripts moved to `scripts/` directory
- Main dashboard renamed to `src/dashboard/app.py`

## ✅ Clean Project Status
- ✅ No duplicate dashboard files
- ✅ Organized test files
- ✅ Organized scripts
- ✅ Clean directory structure
- ✅ Single main dashboard file
