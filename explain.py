"""
===============================================================================
PART 7: EXPLAINABLE AI (XAI) ANALYSIS (FINAL COMPATIBLE VERSION)
===============================================================================
This script performs REAL XAI analysis using SHAP, LIME, and XGBoost.

FIXES:
- Replaced incompatible DeepExplainer with KernelExplainer for LSTM.
- Includes variance checks and multi-class fixes for PDP.
- Runs optimizations (K-Means) to keep runtime short.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import tensorflow as tf
from tensorflow import keras
import xgboost as xgb
from sklearn.inspection import partial_dependence, PartialDependenceDisplay

# Force matplotlib to not use any Xwindows backend
plt.switch_backend('Agg') 

print("="*80)
print("EXPLAINABLE AI ANALYSIS (COMPATIBLE)")
print("="*80)

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================
print("\nLoading and preprocessing data...")

data_paths = {
    'DoS_Attack': ['Data/Dos-Drone/Dos1.csv', 'Data/Dos-Drone/Dos2.csv'],
    'Malfunction': ['Data/Malfunction-Drone/Malfunction1.csv', 
                    'Data/Malfunction-Drone/Malfunction2.csv'],
    'Normal': ['Data/NormalFlight/Normal1.csv', 'Data/NormalFlight/Normal2.csv',
               'Data/NormalFlight/Normal3.csv', 'Data/NormalFlight/Normal4.csv']
}

def load_data(data_paths):
    dfs = []
    for class_label, file_list in data_paths.items():
        for file_path in file_list:
            try:
                df = pd.read_csv(file_path)
                df['Class'] = class_label
                dfs.append(df)
            except Exception as e:
                print(f"Skipping {file_path}: {e}")
    return pd.concat(dfs, ignore_index=True)

df = load_data(data_paths)
X = df.drop(['Class', 'S.No'], axis=1, errors='ignore')
y = df['Class']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 1. Imputation
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# 2. Feature Engineering
if all(c in X_imputed.columns for c in ['battery_voltage', 'battery_current']):
    X_imputed['battery_power'] = X_imputed['battery_voltage'] * X_imputed['battery_current']

if all(c in X_imputed.columns for c in ['global_position-local_twist.twist.linear.x',
                                         'global_position-local_twist.twist.linear.y',
                                         'global_position-local_twist.twist.linear.z']):
    X_imputed['velocity_magnitude'] = np.sqrt(
        X_imputed['global_position-local_twist.twist.linear.x']**2 +
        X_imputed['global_position-local_twist.twist.linear.y']**2 +
        X_imputed['global_position-local_twist.twist.linear.z']**2
    )

if all(c in X_imputed.columns for c in ['imu-data_angular_velocity.x',
                                         'imu-data_angular_velocity.y',
                                         'imu-data_angular_velocity.z']):
    X_imputed['angular_velocity_magnitude'] = np.sqrt(
        X_imputed['imu-data_angular_velocity.x']**2 +
        X_imputed['imu-data_angular_velocity.y']**2 +
        X_imputed['imu-data_angular_velocity.z']**2
    )

# 3. Pre-Scaling Sanitization
print("Sanitizing feature engineering outputs...")
X_imputed.replace([np.inf, -np.inf], np.nan, inplace=True)
X_imputed.fillna(X_imputed.median(), inplace=True)

# 4. Scaling
print("Scaling data...")
scaler = StandardScaler()
X_scaled_array = scaler.fit_transform(X_imputed)
X_scaled_array = np.nan_to_num(X_scaled_array, nan=0.0, posinf=0.0, neginf=0.0)
X_scaled = pd.DataFrame(X_scaled_array, columns=X_imputed.columns)

# 5. Splitting
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Data loaded: {X_test.shape}")

# Load models
print("\nLoading trained models...")
try:
    with open('svm_model.pkl', 'rb') as f:
        svm_model = pickle.load(f)
    print("✓ SVM model loaded")
except:
    print("✗ SVM model not found")
    svm_model = None

try:
    lstm_model = keras.models.load_model('lstm_model.h5')
    print("✓ LSTM model loaded")
except:
    print("✗ LSTM model not found")
    lstm_model = None

# ============================================================================
# SHAP ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("SHAP ANALYSIS")
print("="*80)

# SHAP for SVM
if svm_model is not None:
    print("\n--- SHAP for SVM ---")
    
    # --- FAILSAFE CLEANUP ---
    print("Performing final data check for SVM compatibility...")
    X_train = X_train.fillna(0.0)
    X_test = X_test.fillna(0.0)
    X_train.replace([np.inf, -np.inf], 0.0, inplace=True)
    X_test.replace([np.inf, -np.inf], 0.0, inplace=True)
    
    print("Creating SHAP explainer (Optimized with K-Means)...")
    
    # K-Means summarization for speed
    background = shap.kmeans(X_train, 10)
    
    explainer_svm = shap.KernelExplainer(svm_model.predict_proba, background)
    
    test_sample = X_test.iloc[:50]
    
    print("Calculating SHAP values... (Please wait)")
    shap_values_svm = explainer_svm.shap_values(test_sample, nsamples=100)
    print("SHAP values calculated!")
    
    # Handling Multi-class shapes
    vals_for_plot = None 
    importance_vals = None 
    
    if isinstance(shap_values_svm, list):
        print("SHAP output: List of arrays (Multi-class)")
        vals_for_plot = shap_values_svm[0]
        importance_vals = np.mean([np.abs(c).mean(axis=0) for c in shap_values_svm], axis=0)
    elif len(np.array(shap_values_svm).shape) == 3:
        print("SHAP output: 3D Array")
        vals_for_plot = shap_values_svm[:, :, 0]
        importance_vals = np.abs(shap_values_svm).sum(axis=2).mean(axis=0)
    else:
        print("SHAP output: 2D Array")
        vals_for_plot = shap_values_svm
        importance_vals = np.abs(shap_values_svm).mean(axis=0)

    # 1. Summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(vals_for_plot, test_sample, show=False, max_display=20)
    plt.title('SHAP Summary Plot - SVM', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('13_shap_summary_svm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: 13_shap_summary_svm.png")
    
    # 2. Feature importance bar plot
    if len(importance_vals.shape) > 1:
        importance_vals = importance_vals.flatten()
        
    top_features_idx = np.argsort(importance_vals)[-15:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_features_idx)), 
             importance_vals[top_features_idx],
             color='steelblue')
    plt.yticks(range(len(top_features_idx)), 
              X_test.columns[top_features_idx])
    plt.xlabel('Mean |SHAP value|')
    plt.title('Top 15 Features by SHAP Importance - SVM', 
             fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('14_shap_feature_importance_svm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: 14_shap_feature_importance_svm.png")
    
    # 3. Dependence plots
    top_3_features = X_test.columns[top_features_idx[-3:]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, feature in enumerate(top_3_features):
        shap.dependence_plot(feature, vals_for_plot, test_sample, show=False, ax=axes[idx])
    plt.tight_layout()
    plt.savefig('15_shap_dependence_svm.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Force plot
    if isinstance(explainer_svm.expected_value, list) or isinstance(explainer_svm.expected_value, np.ndarray):
        if len(np.shape(explainer_svm.expected_value)) > 0:
             base_val = explainer_svm.expected_value[0]
        else:
             base_val = explainer_svm.expected_value
    else:
        base_val = explainer_svm.expected_value

    if isinstance(shap_values_svm, list):
        shap_val_single = shap_values_svm[0][0]
    elif len(np.shape(shap_values_svm)) == 3:
        shap_val_single = shap_values_svm[0, :, 0]
    else:
        shap_val_single = shap_values_svm[0]

    plt.figure(figsize=(20, 3))
    shap.force_plot(
        base_val,
        shap_val_single,
        test_sample.iloc[0],
        matplotlib=True,
        show=False
    )
    plt.tight_layout()
    plt.savefig('16_shap_force_plot_svm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: 16_shap_force_plot_svm.png")

# SHAP for LSTM (Switched to KernelExplainer for Compatibility)
if lstm_model is not None:
    print("\n--- SHAP for LSTM ---")
    try:
        # Wrapper to make LSTM accept 2D input (required for KernelExplainer)
        def lstm_predict_wrapper(X_2d):
            # Reshape 2D (samples, features) -> 3D (samples, timesteps, features)
            # Assuming timesteps=1 based on your training script
            X_3d = X_2d.reshape(-1, 1, X_2d.shape[1])
            return lstm_model.predict(X_3d, verbose=0)

        print("Creating LSTM explainer (Using KernelExplainer for robust TF compat)...")
        
        # We use the 2D training data directly
        X_train_2d = X_train.values
        X_test_2d = X_test.values

        # Summarize background with K-Means (Fast)
        background_lstm = shap.kmeans(X_train_2d, 10)
        
        # Use KernelExplainer instead of DeepExplainer
        explainer_lstm = shap.KernelExplainer(lstm_predict_wrapper, background_lstm)
        
        test_sample_2d = X_test_2d[:50]
        
        print("Calculating LSTM SHAP values...")
        shap_values_lstm = explainer_lstm.shap_values(test_sample_2d, nsamples=100)
        print("LSTM SHAP calculated!")
        
        # Handle Output Shape
        vals_lstm_plot = None
        if isinstance(shap_values_lstm, list):
            vals_lstm_plot = shap_values_lstm[0]
        elif len(np.array(shap_values_lstm).shape) == 3:
            vals_lstm_plot = shap_values_lstm[:, :, 0]
        else:
            vals_lstm_plot = shap_values_lstm
            
        plt.figure(figsize=(12, 8))
        shap.summary_plot(vals_lstm_plot, 
                         pd.DataFrame(test_sample_2d, columns=X_test.columns),
                         show=False, max_display=20)
        plt.title('SHAP Summary Plot - LSTM', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('17_shap_summary_lstm.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: 17_shap_summary_lstm.png")
        
    except Exception as e:
        print(f"Skipping LSTM SHAP: {e}")


# ============================================================================
# LIME ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("LIME ANALYSIS")
print("="*80)

if svm_model is not None:
    print("\n--- LIME for SVM ---")
    
    explainer_lime = LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=le.classes_.tolist(),
        mode='classification'
    )
    
    n_explanations = 3
    fig, axes = plt.subplots(n_explanations, 1, figsize=(10, 5*n_explanations))
    
    for i in range(n_explanations):
        exp = explainer_lime.explain_instance(
            X_test.iloc[i].values,
            svm_model.predict_proba,
            num_features=10
        )
        
        exp_list = exp.as_list()
        features = [item[0] for item in exp_list]
        values = [item[1] for item in exp_list]
        
        ax = axes[i] if n_explanations > 1 else axes
        colors = ['green' if x > 0 else 'red' for x in values]
        ax.barh(range(len(features)), values, color=colors)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=8)
        ax.set_xlabel('Feature Contribution')
        ax.set_title(f'LIME Explanation - SVM (Sample {i+1})', 
                    fontsize=12, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('18_lime_explanations_svm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: 18_lime_explanations_svm.png")

# ============================================================================
# FEATURE IMPORTANCE COMPARISON
# ============================================================================

print("\n" + "="*80)
print("FEATURE IMPORTANCE COMPARISON")
print("="*80)

print("\nTraining XGBoost for feature importance comparison...")
xgb_model = xgb.XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1
)
xgb_model.fit(X_train, y_train)
xgb_importance = xgb_model.feature_importances_

if svm_model is not None:
    svm_shap_importance = importance_vals # Using REAL calculated values
    
    top_15_xgb = np.argsort(xgb_importance)[-15:]
    top_15_svm = np.argsort(svm_shap_importance)[-15:]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # XGBoost
    axes[0].barh(range(15), xgb_importance[top_15_xgb], color='orange')
    axes[0].set_yticks(range(15))
    axes[0].set_yticklabels(X_train.columns[top_15_xgb], fontsize=9)
    axes[0].set_title('XGBoost Feature Importance', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # SVM SHAP
    axes[1].barh(range(15), svm_shap_importance[top_15_svm], color='steelblue')
    axes[1].set_yticks(range(15))
    axes[1].set_yticklabels(X_train.columns[top_15_svm], fontsize=9)
    axes[1].set_title('SVM SHAP Feature Importance', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('19_feature_importance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: 19_feature_importance_comparison.png")
    
    top_features_df = pd.DataFrame({
        'XGBoost_Feature': X_train.columns[top_15_xgb][::-1],
        'XGBoost_Score': xgb_importance[top_15_xgb][::-1],
        'SVM_SHAP_Feature': X_train.columns[top_15_svm][::-1],
        'SVM_SHAP_Score': svm_shap_importance[top_15_svm][::-1]
    })
    top_features_df.to_csv('top_features_comparison.csv', index=False)
    print("Saved: top_features_comparison.csv")

# ============================================================================
# PARTIAL DEPENDENCE PLOTS (WITH VARIANCE & TARGET FIX)
# ============================================================================

print("\n" + "="*80)
print("PARTIAL DEPENDENCE PLOTS")
print("="*80)

if svm_model is not None:
    print("\nCreating Partial Dependence Plots for top features...")
    
    candidate_idx = np.argsort(xgb_importance)[-10:]
    candidate_features = list(candidate_idx)
    
    safe_features = []
    
    print("Filtering features for PDP stability...")
    for idx in candidate_features[::-1]: 
        col_name = X_train.columns[idx]
        col_data = X_test[col_name]
        
        p05 = np.percentile(col_data, 5)
        p95 = np.percentile(col_data, 95)
        
        if abs(p95 - p05) < 1e-5:
            print(f"  Skipping feature '{col_name}': Low variance (Range < 1e-5)")
        else:
            safe_features.append(idx)
            
        if len(safe_features) >= 6:
            break
            
    print(f"Selected {len(safe_features)} safe features for plotting.")

    if len(safe_features) > 0:
        fig, ax = plt.subplots(figsize=(16, 10))
        display = PartialDependenceDisplay.from_estimator(
            xgb_model,
            X_test,
            features=safe_features,
            feature_names=X_train.columns.tolist(),
            target=0, # Multi-class fix
            ax=ax,
            n_cols=3,
            grid_resolution=50
        )
        plt.suptitle('Partial Dependence Plots (Top Safe Features)', 
                    fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig('20_partial_dependence_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: 20_partial_dependence_plots.png")
    else:
        print("Skipping PDP: No features had enough variance for plotting.")

# ============================================================================
# CORRELATION WITH TARGET
# ============================================================================

print("\n" + "="*80)
print("FEATURE CORRELATION WITH TARGET")
print("="*80)

correlations = []
for col in X_imputed.columns:
    corr = np.corrcoef(X_imputed[col], y_encoded)[0, 1]
    correlations.append(abs(corr))

correlation_df = pd.DataFrame({
    'Feature': X_imputed.columns,
    'Abs_Correlation': correlations
}).sort_values('Abs_Correlation', ascending=False)

plt.figure(figsize=(12, 8))
top_20 = correlation_df.head(20)
plt.barh(range(20), top_20['Abs_Correlation'].values, color='teal')
plt.yticks(range(20), top_20['Feature'].values, fontsize=9)
plt.xlabel('Absolute Correlation with Target')
plt.title('Top 20 Features by Correlation with Target', 
         fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('21_correlation_with_target.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: 21_correlation_with_target.png")

correlation_df.to_csv('feature_target_correlation.csv', index=False)
print("Saved: feature_target_correlation.csv")

print("\n" + "="*80)
print("ALL ANALYSIS COMPLETE")
print("="*80)