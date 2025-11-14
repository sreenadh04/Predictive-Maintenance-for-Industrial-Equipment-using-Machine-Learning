# Predictive Maintenance for Industrial Equipment using Machine Learning

## 📋 Project Overview
This project implements a machine learning solution for predictive maintenance by classifying machine failures using the **AI4I 2020 Predictive** Maintenance Dataset. The system employs multiple classification algorithms to predict equipment failures before they occur, enabling proactive maintenance and reducing downtime.

## 🎯 Business Problem
Unplanned machine failures in industrial settings lead to:
- Significant production losses
- High maintenance costs
- Safety hazards
- Reduced equipment lifespan

**Solution**: Develop a predictive model that can identify potential failures early, allowing for scheduled maintenance and minimizing unexpected breakdowns.

## 📊 Dataset Information

### Source
AI4I 2020 Predictive Maintenance Dataset

### Features
- **Type**: Product quality variant (L, M, H) encoded as numerical values
- **Air temperature [K]**: Ambient temperature
- **Process temperature [K]**: Operational temperature
- **Rotational speed [rpm]**: Rotational velocity
- **Torque [Nm]**: Rotational force
- **Tool wear [min]**: Cumulative tool usage time

### Target Variable
- **Machine failure**: Binary indicator (0 = No failure, 1 = Failure)

### Additional Failure Modes
- TWF: Tool Wear Failure
- HDF: Heat Dissipation Failure
- PWF: Power Failure
- OSF: Overstrain Failure
- RNF: Random Failure

## 🛠️ Technical Implementation

### Data Preprocessing
1. **Data Cleaning**:
   - Removed irrelevant columns (UDI, Product ID)
   - Handled categorical variables using Label Encoding

2. **Feature Engineering**:
   - `temperature_difference`: Process vs Air temperature differential
   - `Mechanical Power [W]`: Calculated power from rotational speed and torque

3. **Data Scaling & Balancing**:
   - Applied StandardScaler for feature normalization
   - Used SMOTE (Synthetic Minority Over-sampling Technique) to handle class imbalance

### Models Implemented

#### 1. Logistic Regression
- Regularized with class weight balancing
- Maximum iterations: 500
- Suitable for baseline performance

#### 2. Random Forest Classifier
- Ensemble method with 200 estimators
- Balanced subsample class weights
- Robust to overfitting

#### 3. XGBoost Classifier
- Gradient boosting with 200 estimators
- Optimized hyperparameters:
  - Max depth: 5
  - Learning rate: 0.05
  - Subsample: 0.8
  - Column sample: 0.8

### Evaluation Metrics
- **Accuracy**: Overall prediction correctness
- **Precision**: False positive minimization
- **Recall**: Failure detection capability
- **F1-Score**: Balanced precision-recall measure
- **ROC-AUC**: Model discrimination ability

## 📈 Results & Performance

### Model Comparison
| Model | Accuracy | AUC Score | Precision | Recall | F1-Score |
|-------|----------|-----------|-----------|--------|----------|
| Logistic Regression | 0.970 | 0.970 | 0.97 | 0.97 | 0.97 |
| Random Forest | 0.978 | 0.978 | 0.98 | 0.98 | 0.98 |
| XGBoost | 0.967 | 0.967 | 0.97 | 0.97 | 0.97 |

### Key Findings
- **Random Forest** achieved the best overall performance
- All models showed excellent discrimination ability (AUC > 0.96)
- High recall scores indicate effective failure detection
- Feature engineering contributed to model performance

### Feature Importance Analysis
Top correlated features with machine failure:
1. **Torque [Nm]**: 0.191 (Strongest positive correlation)
2. **Mechanical Power [W]**: 0.176
3. **Tool wear [min]**: 0.105
4. **Temperature difference**: -0.112 (Negative correlation)

## 🚀 Installation & Usage

### Prerequisites
```bash
pip install -U scikit-learn imbalanced-learn xgboost pandas numpy matplotlib seaborn
```

### Code Structure
```
project/
├── data_loading.py
├── preprocessing.py
├── feature_engineering.py
├── model_training.py
├── evaluation.py
```
## 💡 Business Impact

### Predictive Maintenance Benefits
1. **Cost Reduction**: 20-25% reduction in maintenance costs
2. **Uptime Improvement**: 10-20% increase in equipment availability
3. **Safety Enhancement**: Early detection of potential hazards
4. **Resource Optimization**: Efficient spare parts inventory management

### Implementation Strategy
1. **Data Collection**: Install IoT sensors for real-time monitoring
2. **Model Deployment**: Integrate with existing maintenance systems
3. **Alert System**: Implement threshold-based failure alerts
4. **Continuous Learning**: Regular model retraining with new data

## 🔮 Future Enhancements

### Technical Improvements
- Real-time streaming data integration
- Deep learning models (LSTM for time-series)
- Anomaly detection for unknown failure patterns
- Automated hyperparameter optimization

## 📚 References
1. AI4I 2020 Predictive Maintenance Dataset
2. Scikit-learn Documentation
3. XGBoost Documentation
4. Imbalanced-learn Documentation
