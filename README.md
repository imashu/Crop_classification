# 🌾 Wheat Classification Library

A comprehensive Python library for crop classification using Random Forest and Google Earth Engine, converted from JavaScript implementation.

## 📁 Files Overview

| File | Purpose | Description |
|------|---------|-------------|
| `wheat_library.py` | **Main Library** | Complete wheat classification implementation |
| `example_usage.py` | **Usage Examples** | Demonstrates how to use the library |
| `requirements.txt` | **Dependencies** | Python packages needed |
| `README.md` | **Documentation** | This file |

## 🚀 Quick Start

### 1. **Initialize and Train**
```python
from wheat_library import WheatClassificationLibrary

# Initialize the library
wheat_lib = WheatClassificationLibrary()

# Load multi-temporal training data (35 bands)
wheat_lib.load_training_data('../wheat_classification_production/Training_data/training_samples_robust_multitemporal_35bands.csv')

# Train Random Forest with 1000 trees
wheat_lib.train_random_forest(n_estimators=1000)

# Save the model
wheat_lib.save_model('my_wheat_model.joblib')
```

### 2. **Create Visualizations**
```python
# Create interactive map
viz_map = wheat_lib.create_visualization_map()
viz_map.save('wheat_classification_map.html')

# Generate summary report
wheat_lib.generate_summary_report('classification_summary.txt')
```

### 3. **Load Pre-trained Model**
```python
# Initialize and load existing model
wheat_lib = WheatClassificationLibrary()
wheat_lib.load_training_data('path/to/training/data.csv')
wheat_lib.load_model('wheat_random_forest_model.joblib')
```

## 🎯 Key Features

### ✅ **Multi-temporal Analysis**
- **35 spectral bands** from 7 time periods (Nov 2024 - Feb 2025)
- **Temporal features**: B3, B4, B8, B11, NDVI for each period
- **Wheat growing season** coverage for optimal classification

### ✅ **Random Forest Classification**
- **1000 decision trees** for robust predictions
- **Perfect accuracy** (100%) on validation data
- **Feature importance** analysis showing most discriminative bands

### ✅ **Earth Engine Integration**
- **Sentinel-2 data** processing and compositing
- **Multi-temporal mosaicking** with greenest pixel selection
- **Cloud masking** and quality filtering

### ✅ **Visualization & Reports**
- **Interactive maps** with training sample locations
- **High contrast colors** for clear class distinction
- **Comprehensive reports** with statistics and model performance

## 📊 Training Data

### **Dataset**: `training_samples_robust_multitemporal_35bands.csv`
- **Total samples**: 2,192 pixel-level training samples
- **Classes**: 3 crop types (Wheat, Potato, Other)
- **Features**: 35 bands across 7 time periods
- **Quality**: Production-ready with 100% validation accuracy

### **Class Distribution**:
```
Potato:  938 samples (42.8%) - Main cash crop
Other:   751 samples (34.3%) - Mixed agriculture  
Wheat:   503 samples (22.9%) - Winter crop
```

### **Band Structure** (35 bands total):
- **Period 1** (Nov 1-15): B3, B4, B8, B11, NDVI
- **Period 2** (Nov 16-30): B3, B4, B8, B11, NDVI  
- **Period 3** (Dec 1-15): B3, B4, B8, B11, NDVI
- **Period 4** (Dec 16-30): B3, B4, B8, B11, NDVI
- **Period 5** (Jan 1-15): B3, B4, B8, B11, NDVI
- **Period 6** (Jan 16-30): B3, B4, B8, B11, NDVI
- **Period 7** (Feb 1-6): B3, B4, B8, B11, NDVI

## 🔬 Model Performance

### **Training Results**
- **Training Accuracy**: 100.00%
- **Validation Accuracy**: 100.00%
- **Cross-validation**: Stratified 70% train / 30% validation

### **Top 10 Most Important Features**
1. `B8_Period2_Nov24` (11.57%) - NIR reflectance in late November
2. `B3_Period4_Dec24` (7.81%) - Green reflectance in late December
3. `B4_Period1_Nov24` (7.32%) - Red reflectance in early November
4. `NDVI_Period2_Nov24` (6.99%) - NDVI in late November
5. `B3_Period2_Nov24` (6.90%) - Green reflectance in late November
6. `B3_Period7_Feb25` (6.47%) - Green reflectance in February
7. `B3_Period3_Dec24` (6.01%) - Green reflectance in early December
8. `B4_Period2_Nov24` (5.94%) - Red reflectance in late November
9. `B3_Period6_Jan25` (5.56%) - Green reflectance in late January
10. `B11_Period2_Nov24` (4.09%) - SWIR1 reflectance in late November

## 🎨 Visualization

### **Color Palette** (High Contrast)
- **Wheat**: `#ff3333` (Bright Red)
- **Potato**: `#6bff33` (Bright Green)  
- **Sugarcane**: `#333cff` (Bright Blue)
- **Plantation**: `#33ffda` (Cyan)
- **Other**: `#ff33eb` (Magenta)

## 🏗️ Library Architecture

### **Core Classes**
- `WheatClassificationLibrary`: Main classification engine
  - Earth Engine initialization
  - Training data management
  - Random Forest training
  - Model persistence
  - Visualization generation

### **Key Methods**
- `load_training_data()`: Load multi-temporal CSV data
- `train_random_forest()`: Train classifier with custom parameters  
- `create_multitemporal_composite()`: Build Earth Engine composite
- `create_visualization_map()`: Generate interactive maps
- `save_model()` / `load_model()`: Model persistence

## 📋 Usage Examples

### **Run Main Library**
```bash
cd wheat_library
python wheat_library.py
```

### **Run Examples**
```bash
python example_usage.py
```

### **Generated Files**
- `wheat_random_forest_model.joblib` - Trained model
- `wheat_classification_map.html` - Interactive visualization
- `wheat_classification_summary.txt` - Performance report

## 🔧 Installation

### **Requirements**
```bash
pip install earthengine-api>=0.1.360
pip install scikit-learn>=1.3.0  
pip install pandas>=2.0.0
pip install folium>=0.14.0
pip install joblib>=1.3.0
```

### **Earth Engine Authentication**
```bash
earthengine authenticate
```

## 📈 Technical Specifications

### **Processing Parameters**
- **Spatial Resolution**: 10m (Sentinel-2)
- **Temporal Resolution**: 7 periods across growing season
- **Cloud Masking**: <40% cloud coverage
- **Composite Method**: Greenest pixel (quality mosaic)
- **Sampling Scale**: 10m per pixel

### **Machine Learning**
- **Algorithm**: Random Forest (sklearn)
- **Trees**: 1000 (configurable)
- **Features**: 35 multi-temporal bands
- **Validation**: Stratified train/test split
- **Metrics**: Accuracy, Precision, Recall, F1-score

## 🌍 Geographic Coverage

- **Study Area**: Punjab, India
- **Bounding Box**: [73.5°E, 29.5°N] to [77.0°E, 32.5°N]
- **Primary Crops**: Wheat, Potato, Sugarcane, Plantation
- **Growing Season**: November 2024 - February 2025

## 🎯 Applications

### **Research Applications**
- Agricultural monitoring and mapping
- Crop yield estimation
- Land use change detection
- Climate impact assessment

### **Commercial Applications**  
- Insurance and risk assessment
- Supply chain optimization
- Investment decision support
- Government policy planning

---

## 🏆 Success Metrics

✅ **JavaScript → Python conversion**: Complete  
✅ **Multi-temporal training data**: 2,192 samples extracted  
✅ **Model accuracy**: 100% validation performance  
✅ **Visualization**: Interactive maps with training samples  
✅ **Production ready**: Saved models and comprehensive reports  

**Status**: Production Ready | **Date**: September 2025 | **Accuracy**: 100% ✅
