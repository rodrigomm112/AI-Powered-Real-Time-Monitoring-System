# Real-Time Monitoring System with Artificial Intelligence by Rodrigo Manrique Morante

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange)](https://tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-blue)](https://scikit-learn.org/)

System overload prediction system using Machine Learning and Deep Learning.

## 📋 Description

This project implements a **complete real-time monitoring system** that uses **Artificial Intelligence** to predict operating system overload states preventively. The system collects metrics (CPU, RAM, disk, network), analyzes them and uses ML models to alert about possible problems before they occur.

### 🎯 Key Features

- **Real-Time Metrics Collection**: CPU, memory, disk, network and processes
- **Two AI Models**:
  - **Random Forest**: Classification based on individual features
  - **LSTM (Long Short-Term Memory)**: Time series-based prediction
- **Interactive Dashboard**: Local web application with Streamlit
- **Real-Time Visualizations**: Interactive charts with Plotly
- **Alert System**: Preventive overload notifications
- **Complete Analysis**: Evaluation metrics for academic thesis

---

## 🏗️ Project Structure

```
tesis1/
├── src/                              # Source code
│   ├── data_collector/               # Metrics collection
│   │   ├── __init__.py
│   │   └── collector.py              # SystemMetricsCollector
│   ├── preprocessing/                # Data preprocessing
│   │   ├── __init__.py
│   │   └── preprocessor.py           # DataPreprocessor
│   ├── models/                       # AI models
│   │   ├── __init__.py
│   │   ├── random_forest_model.py    # Random Forest
│   │   └── lstm_model.py             # LSTM
│   ├── prediction/                   # Real-time prediction
│   │   ├── __init__.py
│   │   └── predictor.py              # RealtimePredictor
│   └── utils/                        # Utilities
│       └── logger.py                 # Logging system
├── data/                             # Data and models
│   ├── raw/                          # Raw collected data
│   ├── processed/                    # Processed data
│   └── models_trained/               # Trained models
│       └── plots/                    # Training visualizations
├── config/                           # Configurations
│   └── config.yaml                   # Configuration file
├── logs/                             # Log files
├── notebooks/                        # Jupyter notebooks (analysis)
├── app.py                            # Streamlit dashboard
├── collect_data.py                   # Data collection script
├── train_model.py                    # Training script
├── requirements.txt                  # Dependencies
└── README.md                         # This file
```

---

## 🚀 Installation and Setup (Windows)

### Step 1: Prerequisites

- **Python 3.8 or higher** ([Download here](https://www.python.org/downloads/))
- **Git** (optional, to clone the repository)

### Step 2: Create Virtual Environment

Open **PowerShell** or **CMD** and execute:

```bash
# Navigate to project directory
cd tesis1

# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
.\venv\Scripts\activate

# If using PowerShell and getting errors, first run:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: TensorFlow installation may take several minutes.

---

## 📊 Using the System

### 1️⃣ Collect System Data

The first step is to collect system metrics to train the model.

```bash
# Collect data for 10 minutes (600 seconds)
python collect_data.py --duration 600 --interval 1

# Available options:
# --duration: Duration in seconds (default: 300)
# --interval: Interval between samples in seconds (default: 1)
# --output: CSV file path (default: data/raw/system_metrics.csv)
```

**💡 Collection recommendations**:

During collection, **generate different system states**:

- **Normal State**: Leave the system at rest (first 3-5 minutes)
- **Overload State**: Generate system load:
  - Open multiple applications (browser, Word, Excel, etc.)
  - Play HD videos
  - Copy large files
  - Run compilations or heavy processes

This ensures the model learns to distinguish between normal states and overload.

### 2️⃣ Train the Models

Once data is collected, train the AI models:

```bash
# Train both models (Random Forest and LSTM)
python train_model.py --data data/raw/system_metrics.csv --model both

# Train only Random Forest
python train_model.py --model rf

# Train only LSTM
python train_model.py --model lstm

# Available options:
# --data: Path to data CSV file
# --output: Directory to save models (default: data/models_trained)
# --model: Model to train (rf, lstm, both)
# --sequence-length: Sequence length for LSTM (default: 10)
```

**Training output**:

```
data/models_trained/
├── random_forest_model.pkl          # Random Forest model
├── lstm_model.h5                    # LSTM model
├── lstm_model_config.json           # LSTM configuration
├── scaler.pkl                       # Data scaler
├── rf_metrics.json                  # Random Forest metrics
├── lstm_metrics.json                # LSTM metrics
└── plots/                           # Visualizations
    ├── rf_feature_importance.png    # Feature importance
    ├── rf_confusion_matrix.png      # Confusion matrix RF
    ├── rf_roc_curve.png             # ROC curve RF
    ├── lstm_training_history.png    # LSTM training history
    ├── lstm_confusion_matrix.png    # Confusion matrix LSTM
    └── lstm_roc_curve.png           # ROC curve LSTM
```

### 3️⃣ Run the Dashboard

Start the interactive web application:

```bash
streamlit run app.py
```

The browser will automatically open at `http://localhost:8501`

**Dashboard Features**:

- **Real-Time Metrics**: CPU, RAM, disk and network visualization
- **Preventive Prediction**: Overload alerts with probabilities
- **Interactive Charts**: Historical metrics and predictions
- **Model Selection**: Switch between Random Forest and LSTM
- **Configuration**: Adjust update interval and history

---

## 🧪 Model Validation and Evaluation

### Evaluation Metrics

The system automatically generates the following metrics to include in your thesis:

#### 1. **Accuracy**
- Proportion of correct predictions over total
- **Formula**: `(TP + TN) / (TP + TN + FP + FN)`

#### 2. **Precision**
- Of all overload predictions, how many were correct
- **Formula**: `TP / (TP + FP)`
- **Important for**: Minimizing false alarms

#### 3. **Recall (Sensitivity)**
- Of all real overload cases, how many were detected
- **Formula**: `TP / (TP + FN)`
- **Important for**: Not missing real overload cases

#### 4. **F1-Score**
- Harmonic mean between Precision and Recall
- **Formula**: `2 * (Precision * Recall) / (Precision + Recall)`
- **Important for**: Balance between Precision and Recall

#### 5. **ROC-AUC (Area Under the Curve)**
- Measures model's ability to distinguish classes
- **Range**: 0.0 to 1.0 (1.0 is perfect)
- **Important for**: Evaluating overall performance

### Results Interpretation

The JSON files in `data/models_trained/` contain the metrics:

```json
{
    "accuracy": 0.9245,
    "precision": 0.8876,
    "recall": 0.9102,
    "f1_score": 0.8987,
    "roc_auc": 0.9534,
    "confusion_matrix": [[850, 45], [32, 323]]
}
```

**Confusion Matrix**:

```
                  Predicted
                  Normal  Overload
Actual  Normal      850      45       (TN=850, FP=45)
        Overload     32     323       (FN=32,  TP=323)
```

### Thesis Analysis Example

```
RANDOM FOREST MODEL RESULTS:

1. Overall Accuracy: 92.45%
   - The model correctly classified 92.45% of all samples

2. Precision: 88.76%
   - Out of 100 overload alerts, 89 were correct
   - This implies a low false alarm rate (11.24%)

3. Recall (Sensitivity): 91.02%
   - The model detected 91.02% of real overload cases
   - Only 8.98% of real overloads went unnoticed

4. F1-Score: 89.87%
   - Excellent balance between precision and sensitivity

5. ROC-AUC: 95.34%
   - The model has excellent discrimination capability
   - Very close to optimal (100%)

CONCLUSION: The Random Forest model demonstrated excellent
performance for system overload prediction, with high
precision and early detection capability.
```

---

## 📈 Reporting Results in Thesis

### Results Section

Include the following elements in your document:

#### 1. Model Comparison Table

| Metric     | Random Forest | LSTM   | Best Model |
|------------|---------------|--------|------------|
| Accuracy   | 92.45%        | 90.12% | RF         |
| Precision  | 88.76%        | 91.34% | LSTM       |
| Recall     | 91.02%        | 87.56% | RF         |
| F1-Score   | 89.87%        | 89.41% | RF         |
| ROC-AUC    | 95.34%        | 94.78% | RF         |

#### 2. Visualizations to Include

The images in `data/models_trained/plots/` are perfect for your thesis:

- **Confusion Matrix**: Shows TP, TN, FP, FN
- **ROC Curve**: Demonstrates discriminative capability
- **Feature Importance**: Identifies which metrics are most predictive
- **Training History (LSTM)**: Shows model convergence

#### 3. Important Features Interpretation

Analyze which metrics contribute most to prediction:

```
TOP 5 MOST IMPORTANT FEATURES (Random Forest):

1. cpu_percent (25.3%): CPU usage is the main indicator
2. memory_percent (18.7%): Memory is critical
3. cpu_percent_rolling_mean_10 (12.4%): CPU rolling average
4. process_count (9.8%): Number of active processes
5. memory_used_mb (8.2%): Memory used in MB

These results indicate that CPU and memory-related metrics
are the most reliable predictors of overload.
```

---

## 🎓 Cross-Validation and Additional Experiments

### Cross-Validation

To strengthen your thesis, you can implement cross-validation:

```python
# In train_model.py, modify the train_random_forest function:

from sklearn.model_selection import cross_val_score

# Perform 5-fold cross-validation
cv_scores = cross_val_score(
    rf_model.model, X, y, cv=5, scoring='f1'
)

print(f"F1-Scores per fold: {cv_scores}")
print(f"Average F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

### Robustness Tests

1. **Different collection durations**:
   - Train with 5, 10, 15 minutes of data
   - Compare performance

2. **Different overload thresholds**:
   - Test CPU: 70%, 80%, 90%
   - Analyze impact on metrics

3. **Temporal sensitivity analysis**:
   - Evaluate predictions at 5, 10, 20 seconds before overload

---

## 🔧 Troubleshooting

### Error: "Model not found"

```
ERROR: File data/models_trained/random_forest_model.pkl not found
```

**Solution**: First you must train the model:

```bash
python train_model.py
```

### Error: "Insufficient data for training"

```
ERROR: Insufficient data for training
```

**Solution**: Collect more data:

```bash
python collect_data.py --duration 600
```

At least **300 samples** are recommended (5 minutes at 1 second/sample).

### Error: TensorFlow won't install on Windows

**Solution**: Verify you have Python 3.8-3.11 (not 3.12+):

```bash
python --version
```

If necessary, download Python 3.10 from [python.org](https://www.python.org/downloads/).

### Dashboard doesn't update

**Solution**: Make sure to click "▶️ Start" in the sidebar.

---

## 📚 Main Dependencies

| Library       | Version | Purpose                          |
|---------------|---------|----------------------------------|
| psutil        | 5.9.8   | OS metrics collection            |
| pandas        | 2.1.4   | Data manipulation                |
| scikit-learn  | 1.3.2   | Random Forest and preprocessing  |
| tensorflow    | 2.15.0  | LSTM model                       |
| streamlit     | 1.29.0  | Web dashboard                    |
| plotly        | 5.18.0  | Interactive visualizations       |

---

## 🤝 Contributions and Extensions

### Ideas to Improve the Project

1. **Email/Telegram Alerts**: Send notifications when overload is detected
2. **Multi-class Prediction**: Not just normal/overload, but mild/moderate/severe
3. **Anomaly Detection**: Use Isolation Forest or Autoencoders
4. **Automatic Optimization**: Suggest which processes to close to avoid overload
5. **Mobile Dashboard**: Responsive version for mobile monitoring

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👨‍💻 Author

Rodrigo Manrique Morante

---