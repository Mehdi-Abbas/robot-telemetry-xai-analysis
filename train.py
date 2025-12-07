"""
===============================================================================
MACHINE LEARNING ASSIGNMENT: EXPLAINABLE AI FOR ROBOT TELEMETRY DATA
Models: LSTM, SVM, VAE
===============================================================================
"""

# ============================================================================
# SETUP AND IMPORTS
# ============================================================================

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
from datetime import datetime

# Preprocessing
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer

# Models
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Evaluation
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_recall_fscore_support)

# Explainability
import shap
from lime.lime_tabular import LimeTabularExplainer

# Visualization
try:
    import missingno as msno
except:
    print("missingno not installed, skipping some visualizations")

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)

# CPU optimization
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)

print("="*80)
print("MACHINE LEARNING ASSIGNMENT - ROBOT TELEMETRY XAI")
print("="*80)
print(f"Start time: {datetime.now()}")

# ============================================================================
# PART 1: DATA LOADING
# ============================================================================

print("\n" + "="*80)
print("PART 1: DATA LOADING")
print("="*80)

# ADJUST THESE PATHS TO YOUR ACTUAL DATA LOCATION
data_paths = {
    'DoS_Attack': [
        'Data/Dos-Drone/Dos1.csv',
        'Data/Dos-Drone/Dos2.csv'
    ],
    'Malfunction': [
        'Data/Malfunction-Drone/Malfunction1.csv',
        'Data/Malfunction-Drone/Malfunction2.csv'
    ],
    'Normal': [
        'Data/NormalFlight/Normal1.csv',
        'Data/NormalFlight/Normal2.csv',
        'Data/NormalFlight/Normal3.csv',
        'Data/NormalFlight/Normal4.csv'
    ]
}

def load_data(data_paths):
    """Load all CSV files and add class labels"""
    dfs = []
    for class_label, file_list in data_paths.items():
        for file_path in file_list:
            try:
                print(f"Loading {file_path}...")
                df = pd.read_csv(file_path)
                df['Class'] = class_label
                dfs.append(df)
                print(f"  Loaded {len(df)} records")
            except Exception as e:
                print(f"  Error loading {file_path}: {e}")
    
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal records: {len(combined_df)}")
    print(f"Classes: {combined_df['Class'].value_counts().to_dict()}")
    return combined_df

df = load_data(data_paths)
print(f"\nDataset shape: {df.shape}")

# ============================================================================
# PART 2: EXPLORATORY DATA ANALYSIS & PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("PART 2: DATA PREPROCESSING")
print("="*80)

# 2.1 Class Distribution
print("\n--- Class Distribution ---")
class_counts = df['Class'].value_counts()
print(class_counts)

plt.figure(figsize=(10, 6))
sns.barplot(x=class_counts.index, y=class_counts.values, palette='viridis')
plt.title('Class Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Class')
plt.ylabel('Count')
for i, v in enumerate(class_counts.values):
    plt.text(i, v + 500, str(v), ha='center')
plt.tight_layout()
plt.savefig('01_class_distribution.png', dpi=300)
plt.close()
print("Saved: 01_class_distribution.png")

# 2.2 Separate features and target
X = df.drop(['Class', 'S.No'], axis=1, errors='ignore')
y = df['Class']

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\nClass encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 2.3 Missing Data Analysis
print("\n--- Missing Data Analysis ---")
missing = X.isnull().sum()
missing_pct = (missing / len(X)) * 100
missing_df = pd.DataFrame({
    'Feature': missing.index,
    'Missing_Count': missing.values,
    'Missing_Percent': missing_pct.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Percent', ascending=False)

if len(missing_df) > 0:
    print(f"Features with missing values: {len(missing_df)}")
    print(missing_df.head(15))
    
    if len(missing_df) <= 30:
        plt.figure(figsize=(12, 6))
        plt.barh(missing_df['Feature'], missing_df['Missing_Percent'], color='coral')
        plt.xlabel('Missing Percentage (%)')
        plt.title('Missing Data by Feature', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('02_missing_data.png', dpi=300)
        plt.close()
        print("Saved: 02_missing_data.png")
else:
    print("No missing values found!")

# 2.4 Handle Missing Values
print("\n--- Handling Missing Values (Median Imputation) ---")
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
print(f"Missing values after imputation: {X_imputed.isnull().sum().sum()}")

# 2.5 Outlier Detection
print("\n--- Outlier Detection ---")
key_features = ['battery_voltage', 'battery_current', 'battery_percentage',
                'vfr_hud_groundspeed', 'vfr_hud_altitude', 'CPU_Percent']
key_features = [f for f in key_features if f in X_imputed.columns]

if len(key_features) > 0:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, feature in enumerate(key_features[:6]):
        axes[idx].boxplot(X_imputed[feature].dropna())
        axes[idx].set_title(feature, fontsize=10)
        axes[idx].set_ylabel('Value')
        
        Q1 = X_imputed[feature].quantile(0.25)
        Q3 = X_imputed[feature].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((X_imputed[feature] < (Q1 - 1.5 * IQR)) | 
                   (X_imputed[feature] > (Q3 + 1.5 * IQR))).sum()
        axes[idx].text(0.5, 0.95, f'Outliers: {outliers}', 
                      transform=axes[idx].transAxes, ha='center', va='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('03_outlier_detection.png', dpi=300)
    plt.close()
    print("Saved: 03_outlier_detection.png")

print("Decision: Keeping outliers (may represent attack/malfunction patterns)")

# 2.6 Feature Engineering
print("\n--- Feature Engineering ---")
if all(c in X_imputed.columns for c in ['battery_voltage', 'battery_current']):
    X_imputed['battery_power'] = X_imputed['battery_voltage'] * X_imputed['battery_current']
    print("Created: battery_power")

if all(c in X_imputed.columns for c in ['global_position-local_twist.twist.linear.x',
                                         'global_position-local_twist.twist.linear.y',
                                         'global_position-local_twist.twist.linear.z']):
    X_imputed['velocity_magnitude'] = np.sqrt(
        X_imputed['global_position-local_twist.twist.linear.x']**2 +
        X_imputed['global_position-local_twist.twist.linear.y']**2 +
        X_imputed['global_position-local_twist.twist.linear.z']**2
    )
    print("Created: velocity_magnitude")

if all(c in X_imputed.columns for c in ['imu-data_angular_velocity.x',
                                         'imu-data_angular_velocity.y',
                                         'imu-data_angular_velocity.z']):
    X_imputed['angular_velocity_magnitude'] = np.sqrt(
        X_imputed['imu-data_angular_velocity.x']**2 +
        X_imputed['imu-data_angular_velocity.y']**2 +
        X_imputed['imu-data_angular_velocity.z']**2
    )
    print("Created: angular_velocity_magnitude")

print(f"Total features: {X_imputed.shape[1]}")

print("\n--- SAFETY CLEANUP: Handling Infs and NaNs from Feature Engineering ---")

# 1. Replace Infinite values with NaN (Infinite values crash Scalers/SVMs)
X_imputed.replace([np.inf, -np.inf], np.nan, inplace=True)

# 2. Fill any new NaNs created during Feature Engineering with the column median
X_imputed.fillna(X_imputed.median(), inplace=True)

# 3. Verify cleanliness
print(f"NaNs after cleanup: {X_imputed.isnull().sum().sum()}")
print(f"Infs after cleanup: {np.isinf(X_imputed.values).sum()}")

# 2.7 Feature Distributions
print("\n--- Feature Distributions ---")
dist_features = [f for f in ['battery_voltage', 'battery_percentage', 'vfr_hud_groundspeed',
                              'CPU_Percent', 'velocity_magnitude', 'angular_velocity_magnitude']
                 if f in X_imputed.columns]

if len(dist_features) > 0:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, feature in enumerate(dist_features[:6]):
        axes[idx].hist(X_imputed[feature].dropna(), bins=50, color='skyblue', edgecolor='black')
        axes[idx].set_title(f'{feature}', fontsize=10)
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('04_feature_distributions.png', dpi=300)
    plt.close()
    print("Saved: 04_feature_distributions.png")

# 2.8 Correlation Analysis
print("\n--- Correlation Analysis ---")
sample = X_imputed.sample(min(5000, len(X_imputed)), random_state=42)
corr_features = sample.columns[:30]
corr_matrix = sample[corr_features].corr()

plt.figure(figsize=(16, 14))
sns.heatmap(corr_matrix, cmap='coolwarm', center=0, square=True, 
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('05_correlation_heatmap.png', dpi=300)
plt.close()
print("Saved: 05_correlation_heatmap.png")

# 2.9 Normalization
print("\n--- Data Normalization (StandardScaler) ---")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
X_scaled = pd.DataFrame(X_scaled, columns=X_imputed.columns)

# 2.10 Train/Val/Test Split
print("\n--- Data Splitting (70/15/15) ---")
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Train dist: {np.bincount(y_train)}")
print(f"Val dist: {np.bincount(y_val)}")
print(f"Test dist: {np.bincount(y_test)}")

# ============================================================================
# PART 3: MODEL 1 - LSTM
# ============================================================================

print("\n" + "="*80)
print("PART 3: MODEL 1 - LSTM")
print("="*80)

# Reshape for LSTM
timesteps = 1
n_features = X_train.shape[1]

X_train_lstm = X_train.values.reshape(-1, timesteps, n_features)
X_val_lstm = X_val.values.reshape(-1, timesteps, n_features)
X_test_lstm = X_test.values.reshape(-1, timesteps, n_features)

print(f"LSTM input shape: {X_train_lstm.shape}")

# Convert to categorical
y_train_cat = keras.utils.to_categorical(y_train, 3)
y_val_cat = keras.utils.to_categorical(y_val, 3)
y_test_cat = keras.utils.to_categorical(y_test, 3)

# Build LSTM
print("\n--- Building LSTM Model ---")
lstm_model = keras.Sequential([
    layers.LSTM(128, return_sequences=True, input_shape=(timesteps, n_features)),
    layers.Dropout(0.3),
    layers.LSTM(64),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(3, activation='softmax')
])

lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(lstm_model.summary())

# Train LSTM
print("\n--- Training LSTM ---")
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

history_lstm = lstm_model.fit(
    X_train_lstm, y_train_cat,
    validation_data=(X_val_lstm, y_val_cat),
    epochs=50,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Plot training curves
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_lstm.history['loss'], label='Train')
plt.plot(history_lstm.history['val_loss'], label='Val')
plt.title('LSTM: Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history_lstm.history['accuracy'], label='Train')
plt.plot(history_lstm.history['val_accuracy'], label='Val')
plt.title('LSTM: Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('06_lstm_training.png', dpi=300)
plt.close()
print("Saved: 06_lstm_training.png")

# Evaluate LSTM
y_pred_lstm = lstm_model.predict(X_test_lstm, verbose=0)
y_pred_lstm_classes = np.argmax(y_pred_lstm, axis=1)

print("\n--- LSTM Results ---")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_lstm_classes):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lstm_classes, target_names=le.classes_))

# Confusion Matrix
cm_lstm = confusion_matrix(y_test, y_pred_lstm_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_lstm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('LSTM: Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('07_lstm_confusion_matrix.png', dpi=300)
plt.close()
print("Saved: 07_lstm_confusion_matrix.png")

lstm_model.save('lstm_model.h5')
print("Model saved: lstm_model.h5")

# ============================================================================
# PART 4: MODEL 3 - SVM
# ============================================================================

print("\n" + "="*80)
print("PART 4: MODEL 3 - SVM")
print("="*80)

# ============================================================================
# FAILSAFE CLEANUP: Run this right before PART 4 (SVM)
# ============================================================================
print("\n--- FINAL DATA SANITIZATION (Fixing NaNs/Infs for SVM) ---")

def sanitize_data(df, name):
    df = pd.DataFrame(df)
    # Replace Infinity with NaN
    n_inf = np.isinf(df.values).sum()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Fill NaN with 0 (Since data is Scaled, 0 is the mean)
    n_nan = df.isnull().sum().sum()
    df.fillna(0, inplace=True)
    
    print(f"{name}: Cleaned {n_inf} Infs and {n_nan} NaNs")
    return df

# Apply to all splits
X_train = sanitize_data(X_train, "X_train")
X_test = sanitize_data(X_test, "X_test")
X_val = sanitize_data(X_val, "X_val")

# Re-check to be absolutely sure
if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
    print("CRITICAL WARNING: X_train still contains invalid values!")
else:
    print("Verification Successful: X_train is clean.")

# Grid search on subset
n_grid = min(10000, len(X_train))
print(f"\n--- Hyperparameter Tuning on {n_grid} samples ---")

param_grid = {
    'C': [1, 10, 100],
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 0.01, 0.1]
}

svm_base = SVC(random_state=42, max_iter=1000)
grid_search = GridSearchCV(svm_base, param_grid, cv=3, scoring='accuracy', 
                           n_jobs=-1, verbose=2)

print("Starting Grid Search...")
grid_search.fit(X_train.iloc[:n_grid], y_train[:n_grid])

print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

# Train on full data
print("\n--- Training SVM on Full Training Set ---")
best_svm = SVC(**grid_search.best_params_, random_state=42, 
               probability=True, max_iter=1000)
best_svm.fit(X_train, y_train)

# Evaluate
y_pred_svm = best_svm.predict(X_test)

print("\n--- SVM Results ---")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_svm, target_names=le.classes_))

# Confusion Matrix
cm_svm = confusion_matrix(y_test, y_pred_svm)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('SVM: Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('08_svm_confusion_matrix.png', dpi=300)
plt.close()
print("Saved: 08_svm_confusion_matrix.png")

with open('svm_model.pkl', 'wb') as f:
    pickle.dump(best_svm, f)
print("Model saved: svm_model.pkl")

# ============================================================================
# PART 5: MODEL 5 - VAE
# ============================================================================

print("\n" + "="*80)
print("PART 5: MODEL 5 - VAE")
print("="*80)

latent_dim = 32
input_dim = X_train.shape[1]

# Encoder
encoder_inputs = keras.Input(shape=(input_dim,))
x = layers.Dense(256, activation='relu')(encoder_inputs)
x = layers.Dense(128, activation='relu')(x)
z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

z = Sampling()([z_mean, z_log_var])
encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')

# Decoder
latent_inputs = keras.Input(shape=(latent_dim,))
x = layers.Dense(128, activation='relu')(latent_inputs)
x = layers.Dense(256, activation='relu')(x)
decoder_outputs = layers.Dense(input_dim)(x)
decoder = Model(latent_inputs, decoder_outputs, name='decoder')

# VAE

class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            
            # --- FIX: Calculate Reconstruction Loss Manually ---
            # We use sum of squared errors (SSE) to balance with KL loss
            # tf.square gives (batch, features), reduce_sum gives (batch,)
            recon_loss = tf.reduce_mean(tf.reduce_sum(
                tf.square(data - reconstruction), axis=1))
            
            kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1))
            total_loss = recon_loss + kl_loss
        
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {"loss": self.total_loss_tracker.result(),
                "recon_loss": self.recon_loss_tracker.result(),
                "kl_loss": self.kl_loss_tracker.result()}
    
    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0] # Handle validation data tuples if present
            
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)
        
        # --- FIX: Apply same fix to validation/test step ---
        recon_loss = tf.reduce_mean(tf.reduce_sum(
            tf.square(data - reconstruction), axis=1))
            
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1))
        total_loss = recon_loss + kl_loss
        return {"loss": total_loss, "recon_loss": recon_loss, "kl_loss": kl_loss}

vae = VAE(encoder, decoder)
vae.compile(optimizer=Adam(0.001))

print("\n--- Training VAE ---")
history_vae = vae.fit(
    X_train.values,
    epochs=50,
    batch_size=128,
    validation_data=(X_val.values, None),
    callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
    verbose=1
)

# Plot VAE training
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(history_vae.history['loss'], label='Train')
axes[0].plot(history_vae.history['val_loss'], label='Val')
axes[0].set_title('VAE: Total Loss')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history_vae.history['recon_loss'], label='Train')
axes[1].plot(history_vae.history['val_recon_loss'], label='Val')
axes[1].set_title('VAE: Reconstruction Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(history_vae.history['kl_loss'], label='Train')
axes[2].plot(history_vae.history['val_kl_loss'], label='Val')
axes[2].set_title('VAE: KL Divergence')
axes[2].set_xlabel('Epoch')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('09_vae_training.png', dpi=300)
plt.close()
print("Saved: 09_vae_training.png")

# Use VAE for classification via reconstruction error
z_mean_test, _, _ = vae.encoder.predict(X_test.values, verbose=0)
reconstructed_test = vae.decoder.predict(z_mean_test, verbose=0)
reconstruction_error = np.mean(np.square(X_test.values - reconstructed_test), axis=1)

# Get latent representations
latent_train = vae.encoder.predict(X_train.values, verbose=0)[0]
latent_test = vae.encoder.predict(X_test.values, verbose=0)[0]

# Train simple classifier on latent space
from sklearn.ensemble import RandomForestClassifier
latent_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
latent_clf.fit(latent_train, y_train)
y_pred_vae = latent_clf.predict(latent_test)

print("\n--- VAE Results (via Latent Space Classification) ---")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_vae):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_vae, target_names=le.classes_))

# Confusion Matrix
cm_vae = confusion_matrix(y_test, y_pred_vae)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_vae, annot=True, fmt='d', cmap='Purples',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('VAE: Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('10_vae_confusion_matrix.png', dpi=300)
plt.close()
print("Saved: 10_vae_confusion_matrix.png")

# Visualize latent space
from sklearn.decomposition import PCA
if latent_dim > 2:
    pca = PCA(n_components=2)
    latent_2d = pca.fit_transform(latent_test)
else:
    latent_2d = latent_test

plt.figure(figsize=(10, 8))
for i, class_name in enumerate(le.classes_):
    mask = y_test == i
    plt.scatter(latent_2d[mask, 0], latent_2d[mask, 1], 
               label=class_name, alpha=0.6, s=20)
plt.title('VAE: Latent Space Visualization (PCA)', fontsize=14, fontweight='bold')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('11_vae_latent_space.png', dpi=300)
plt.close()
print("Saved: 11_vae_latent_space.png")

vae.build(input_shape=(None, input_dim))

vae.save_weights('vae_model.weights.h5')
print("Model saved: vae_model.weights.h5")

# ============================================================================
# PART 6: MODEL COMPARISON
# ============================================================================

print("\n" + "="*80)
print("PART 6: MODEL COMPARISON")
print("="*80)

results = {
    'Model': ['LSTM', 'SVM', 'VAE'],
    'Accuracy': [
        accuracy_score(y_test, y_pred_lstm_classes),
        accuracy_score(y_test, y_pred_svm),
        accuracy_score(y_test, y_pred_vae)
    ]
}

# Calculate precision, recall, f1 for each
for model_name, y_pred in [('LSTM', y_pred_lstm_classes), 
                            ('SVM', y_pred_svm), 
                            ('VAE', y_pred_vae)]:
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    results.setdefault('Precision', []).append(p)
    results.setdefault('Recall', []).append(r)
    results.setdefault('F1-Score', []).append(f1)

results_df = pd.DataFrame(results)
print("\nModel Performance Comparison:")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv('model_comparison.csv', index=False)
print("\nSaved: model_comparison.csv")

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#2ecc71', '#e74c3c']

for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    bars = ax.bar(results_df['Model'], results_df[metric], color=colors)
    ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
    ax.set_ylabel(metric)
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}',
               ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('12_model_comparison.png', dpi=300)
plt.close()
print("Saved: 12_model_comparison.png")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("TRAINING COMPLETE - SUMMARY")
print("="*80)

print(f"\nEnd time: {datetime.now()}")

summary_text = f"""
MACHINE LEARNING ASSIGNMENT SUMMARY
====================================

Dataset Information:
--------------------
- Total samples: {len(df)}
- Features: {X_imputed.shape[1]}
- Classes: {len(le.classes_)} ({', '.join(le.classes_)})
- Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}

Model Performance Summary:
--------------------------
{results_df.to_string(index=False)}

Best Model: {results_df.loc[results_df['Accuracy'].idxmax(), 'Model']}
Best Accuracy: {results_df['Accuracy'].max():.4f}

Generated Files:
----------------
Visualizations:
  01_class_distribution.png
  02_missing_data.png
  03_outlier_detection.png
  04_feature_distributions.png
  05_correlation_heatmap.png
  06_lstm_training.png
  07_lstm_confusion_matrix.png
  08_svm_confusion_matrix.png
  09_vae_training.png
  10_vae_latent_space.png
  11_vae_confusion_matrix.png
  12_model_comparison.png

Models:
  lstm_model.h5
  svm_model.pkl
  vae_model.weights.h5

Data:
  model_comparison.csv

Next Steps:
-----------
1. Run the XAI analysis script: python explain.py
2. Review all generated visualizations
3. Compile results into your report
4. Push code to GitHub

Notes:
------
- All models trained and saved successfully
- Preprocessing included median imputation and standardization
- Feature engineering created 3 additional features
- Models optimized for CPU execution
"""

print(summary_text)

# Save summary
with open('training_summary.txt', 'w') as f:
    f.write(summary_text)

print("\nSaved: training_summary.txt")

print("\n" + "="*80)
print("ALL TRAINING COMPLETE!")
print("="*80)
print("\nYou can now run: python explain.py")
print("="*80)