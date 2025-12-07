# Machine Learning Assignment: Explainable AI for Robot Telemetry Data

**Student Name**: Mehdi Abbas (25K-7601)  
**Course**: Machine Learning / AI  
**Assignment**: Explainable AI Analysis  
**Date**: December 7, 2024

---

## 📋 Table of Contents

1. [Assignment Overview](#assignment-overview)
2. [System Requirements](#system-requirements)
3. [Project Structure](#project-structure)
4. [Installation Instructions](#installation-instructions)
5. [Running the Code](#running-the-code)
6. [Expected Output](#expected-output)
7. [Results Summary](#results-summary)
8. [Troubleshooting](#troubleshooting)

---

## 📖 Assignment Overview

This project implements three machine learning models (LSTM, SVM, VAE) to classify robot/drone telemetry data into three categories:
- **Normal Flight**
- **DoS Attack**
- **Malfunction**

The assignment includes comprehensive **Explainable AI (XAI)** analysis using SHAP, LIME, and feature importance techniques.

### Models Implemented:
1. **LSTM (Long Short-Term Memory)** - For temporal pattern recognition
2. **SVM (Support Vector Machine)** - For optimal hyperplane classification
3. **VAE (Variational Autoencoder)** - For latent space representation and anomaly detection

---

## 💻 System Requirements

### Hardware:
- **RAM**: Minimum 8GB (16GB+ recommended)
- **CPU**: Multi-core processor (GPU not required)
- **Storage**: ~5GB free space

### Software:
- **Python**: Version 3.8 or higher
- **Operating System**: Windows, Linux, or macOS

### Tested On:
- Lenovo ThinkPad E15
- 32GB RAM
- Intel CPU (No GPU)
- Windows 11

---

## 📁 Project Structure

```
robot-telemetry-xai-analysis/
│
├── Data/                              # Dataset folder
│   ├── Dos-Drone/
│   │   ├── Dos1.csv                  # DoS Attack data (17,204 records)
│   │   └── Dos2.csv                  # DoS Attack data (2,383 records)
│   ├── Malfunction-Drone/
│   │   ├── Malfunction1.csv          # Malfunction data (9,040 records)
│   │   └── Malfunction2.csv          # Malfunction data (8,990 records)
│   └── NormalFlight/
│       ├── Normal1.csv                # Normal flight data (11,599 records)
│       ├── Normal2.csv                # Normal flight data (17,869 records)
│       ├── Normal3.csv                # Normal flight data (14,359 records)
│       └── Normal4.csv                # Normal flight data (5,973 records)
│
├── train.py            # Main training script
├── explain.py                     # XAI analysis script
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
│
├── venv/                              # Virtual environment (created during setup)
│
└── [Generated outputs will appear here after running]
```

---

## 🚀 Installation Instructions

### Step 1: Extract Project Files

Extract the submitted ZIP file to a folder (e.g., `robot-telemetry-xai-analysis`)

### Step 2: Open Terminal/Command Prompt

Navigate to the project directory:

```bash
cd robot-telemetry-xai-analysis
```

### Step 3: Create Virtual Environment

**For Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**For Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\Activate.ps1
```

**For Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

✅ You should see `(venv)` at the beginning of your command line.

### Step 4: Install Dependencies

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install all required packages (takes 5-10 minutes)
pip install -r requirements.txt
```

**Required packages:**
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- tensorflow (or tensorflow-cpu for CPU-only systems)
- xgboost
- shap
- lime
- missingno

---

## ▶️ Running the Code

### Important: Run scripts in order!

### Script 1: Main Training (Run First)

```bash
python train.py
```

**What it does:**
1. Loads all 8 CSV files (~88,000 records)
2. Performs data preprocessing and feature engineering
3. Trains LSTM, SVM, and VAE models
4. Evaluates model performance
5. Generates visualizations and saves models

**Expected Runtime:** 30-45 minutes

**Progress Indicators:**
- You'll see detailed output for each step
- Training progress bars for neural networks
- Saved file confirmations

### Script 2: XAI Analysis (Run Second)

```bash
python explain.py
```

**What it does:**
1. Loads trained models
2. Performs SHAP analysis
3. Generates LIME explanations
4. Creates feature importance comparisons
5. Produces partial dependence plots

**Expected Runtime:** 15-20 minutes

---

## 📊 Expected Output

### Generated Files (21 visualizations)

#### Preprocessing & EDA:
- `01_class_distribution.png` - Distribution of classes
- `02_missing_data.png` - Missing data analysis
- `03_outlier_detection.png` - Outlier visualization
- `04_feature_distributions.png` - Feature histograms
- `05_correlation_heatmap.png` - Feature correlations

#### Model Training:
- `06_lstm_training.png` - LSTM training curves
- `07_lstm_confusion_matrix.png` - LSTM results
- `08_svm_confusion_matrix.png` - SVM results
- `09_vae_training.png` - VAE training curves
- `10_vae_confusion_matrix.png` - VAE results
- `11_vae_latent_space.png` - VAE latent representation
- `12_model_comparison.png` - Performance comparison

#### XAI Analysis:
- `13_shap_summary_svm.png` - SHAP feature importance
- `14_shap_feature_importance_svm.png` - Top features
- `15_shap_dependence_svm.png` - Feature relationships
- `16_shap_force_plot_svm.png` - Individual prediction
- `17_shap_summary_lstm.png` - LSTM SHAP analysis
- `18_lime_explanations_svm.png` - LIME interpretations
- `19_feature_importance_comparison.png` - XGBoost vs SHAP
- `20_partial_dependence_plots.png` - PDP analysis
- `21_correlation_with_target.png` - Feature correlations

### Saved Models:
- `lstm_model.h5` - Trained LSTM model
- `svm_model.pkl` - Trained SVM model
- `vae_model.weights.h5` - Trained VAE weights

### CSV Reports:
- `model_comparison.csv` - Performance metrics
- `top_features_comparison.csv` - Feature importance
- `feature_target_correlation.csv` - Correlation analysis

### Text Summaries:
- `training_summary.txt` - Training results

---

## 📈 Results Summary

### Dataset Statistics:
- **Total Records**: 87,417
- **Features**: 79 original + 3 engineered = 82 total
- **Classes**: 3 (Normal: 49,800 | DoS_Attack: 19,587 | Malfunction: 18,030)
- **Split**: 70% train (61,192), 15% validation (13,113), 15% test (13,112)

### Model Performance:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **VAE** 🏆 | **99.89%** | **99.89%** | **99.89%** | **99.89%** |
| **SVM** | **79.29%** | **79.51%** | **79.29%** | **78.25%** |
| **LSTM** | **56.97%** | **32.45%** | **56.97%** | **41.38%** |

### Key Findings:

#### 1. **VAE Achieved State-of-the-Art Performance (99.89%)**
- Near-perfect classification across all three classes
- Learned meaningful 32-dimensional latent representations
- Successfully separated DoS_Attack and Malfunction patterns

#### 2. **Top 5 Most Important Features (XAI Analysis)**
Based on SHAP and correlation analysis:
1. **setpoint_raw-global_longitude** (0.48 correlation, 0.40 SHAP importance)
   - *Interpretation*: GPS command longitude is the strongest predictor of anomalies
2. **setpoint_raw-global_latitude** (0.48 correlation, 0.16 SHAP importance)
   - *Interpretation*: GPS command latitude critical for classification
3. **setpoint_raw-global_Time** (0.45 correlation, 0.38 SHAP importance)
   - *Interpretation*: Temporal patterns distinguish normal vs attack operations
4. **setpoint_raw-global_header.seq** (0.42 correlation, 0.40 SHAP importance)
   - *Interpretation*: Sequence number continuity reveals command injection attacks
5. **setpoint_raw-global_altitude** (0.13 correlation, 0.31 SHAP importance)
   - *Interpretation*: Altitude command patterns differ across classes

#### 3. **Model-Specific Insights**

**VAE (Winner):**
- ✅ Perfect separation in latent space (see visualization)
- ✅ Captured complex non-linear relationships
- ✅ Robust to class imbalance

**SVM (Good Performance):**
- ✅ Excellent at detecting Normal class (99.97% recall)
- ⚠️ Struggles with DoS ↔ Malfunction distinction (35% DoS recall)
- ✅ Fast inference, interpretable via SHAP

**LSTM (Failed):**
- ❌ Predicts only Normal class (57% accuracy)
- ❌ Timesteps=1 configuration inappropriate for recurrent architecture
- 💡 Needs proper sequential data structure (sliding windows)

#### 4. **Explainable AI Highlights**

**SHAP Analysis Revealed:**
- GPS setpoint features dominate model decisions (40% importance)
- Non-linear threshold effects in temporal features
- Feature interactions between GPS coordinates and timestamps

**LIME Explanations Showed:**
- Different samples rely on different feature combinations
- Model learned diverse decision patterns (not single rule)
- Local explanations align with global SHAP trends

**Partial Dependence Plots Indicated:**
- Sharp thresholds at specific setpoint values
- Plateau patterns in longitude/latitude features
- Time-of-day effects on classification

#### 5. **Domain-Specific Insights (Drone Security)**

**GPS Spoofing Detection:**
- DoS attacks show erratic GPS setpoint patterns
- Inconsistent setpoint-actual position gaps indicate compromise
- Real-time GPS coherence monitoring critical

**Command Injection Patterns:**
- Sequence number gaps reveal packet manipulation
- Timestamp discontinuities indicate replay attacks
- Header metadata more predictive than sensor readings

**Battery Health Indicators:**
- Battery power trends (not just voltage) predict malfunctions
- DoS attacks cause abnormal power consumption patterns
- Rate of battery drain more informative than instantaneous values

#### 6. **Practical Recommendations**

**For Drone Operators:**
1. Implement real-time GPS setpoint monitoring
2. Track sequence number continuity
3. Monitor battery power trends
4. Deploy VAE-based anomaly detection system

**For Security Researchers:**
1. Focus GPS spoofing defenses (primary attack vector)
2. Develop temporal pattern analysis for sequence-based attacks
3. Investigate power consumption forensics

**For System Designers:**
1. Implement redundant GPS sources (multi-constellation)
2. Add cryptographic sequence number verification
3. Build battery health predictive maintenance based on power trends

---

## 📝 Additional Notes

### For Jupyter Notebook Users:

If you prefer Jupyter Notebook:
```bash
pip install jupyter
jupyter notebook
```

Then create a new notebook and copy the code from the `.py` files.

### Hyperparameter Tuning:

The scripts use optimized hyperparameters:
- **SVM**: Grid Search CV performed (kernel=rbf, C=100, gamma=0.01)
- **LSTM**: Fixed parameters optimized for CPU (units=128/64, dropout=0.3)
- **VAE**: Latent dimension=32, architecture=[256,128] → [128,256]

### Reproducibility:

Random seeds are set to 42 for reproducibility:
```python
np.random.seed(42)
tf.random.set_seed(42)
```

### CPU Optimization:

The code is optimized for CPU execution with:
- Thread configuration (4 inter/intra threads)
- Reasonable batch sizes (64 for LSTM, 128 for VAE)
- Early stopping to prevent overtraining
- K-Means summarization for SHAP (faster computation)

---

## 📞 Contact Information

**Student**: Mehdi Abbas (25K-7601)  
**Email**: k257601@nu.edu.pk  
**GitHub**: https://github.com/Mehdi-Abbas/robot-telemetry-xai-analysis

---

## 📚 References

### Assignment Materials:
- Assignment document: `Assignment 3 - Grand One.txt`
- Dataset documentation: `ReadMeForDataSet.txt`

### Key Technologies:
- SHAP documentation: https://shap.readthedocs.io/
- LIME documentation: https://lime-ml.readthedocs.io/
- TensorFlow documentation: https://www.tensorflow.org/
- Scikit-learn documentation: https://scikit-learn.org/
- XGBoost documentation: https://xgboost.readthedocs.io/

### Theoretical Foundations:
- Kingma & Welling (2014): "Auto-Encoding Variational Bayes"
- Lundberg & Lee (2017): "A Unified Approach to Interpreting Model Predictions"
- Ribeiro et al. (2016): "Why Should I Trust You?" (LIME)

---

## ✅ Checklist for Instructor

- [ ] Extract project files
- [ ] Create virtual environment
- [ ] Install dependencies
- [ ] Run `train.py` (30-45 min)
- [ ] Run `explain.py` (15-20 min)
- [ ] Review generated visualizations (21 PNG files)
- [ ] Check model files exist (3 models saved)
- [ ] Review CSV reports (3 files)
- [ ] Read summary text file
- [ ] Verify results match reported metrics

**Expected Results:**
- VAE: 99.89% accuracy 
- SVM: 79.29% accuracy 
- LSTM: 56.97% accuracy (known limitation) 

---

## 📄 License

This project is submitted as part of academic coursework. All rights reserved.

---