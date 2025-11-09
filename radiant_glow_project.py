# Radiant Glow - Data Processing, Modeling (XGBoost) & EDA
# Engineer: Mohamed Hassan
# Usage: put this script in the same folder as '01K8G6JXE2RW0A7TXEXMJ2V9N7.xlsx' and run: python Radiant_Glow_Project.py

import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

try:
    from xgboost import XGBRegressor
except Exception as e:
    raise ImportError('xgboost is required. Please install it via `pip install xgboost`.')

# -----------------------------
# Config
# -----------------------------
INPUT_FILE = '01K8G6JXE2RW0A7TXEXMJ2V9N7.xlsx'
OUTPUT_DIR = 'radiant_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 1. Load
# -----------------------------
print('\n[1] Loading dataset...')
if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Expected dataset '{INPUT_FILE}' in working directory.")

# try reading Excel with first sheet
data = pd.read_excel(INPUT_FILE)
print(f'Dataset loaded. Shape: {data.shape}')
print('Columns:', data.columns.tolist())

# -----------------------------
# 2. Basic cleaning & column inference
# -----------------------------
print('\n[2] Preprocessing...')
# Lowercase column names for resilience
data.columns = [c.strip() for c in data.columns]

# Common expected columns (best-effort)
expected_cols = {
    'date': None,
    'revenue': None,
    'servicetype': None,
    'channel': None,
    'timeofday': None,
    'customertype': None,
    'adspend': None,
    'conversions': None
}

col_map = {}
for c in data.columns:
    lc = c.lower()
    if 'date' in lc:
        col_map['date'] = c
    elif 'revenue' in lc:
        col_map['revenue'] = c
    elif 'service' in lc and 'type' in lc:
        col_map['servicetype'] = c
    elif 'channel' in lc:
        col_map['channel'] = c
    elif 'time' in lc and 'day' in lc or lc in ('timeofday', 'time_of_day'):
        col_map['timeofday'] = c
    elif 'customer' in lc and 'type' in lc or lc == 'customertype':
        col_map['customertype'] = c
    elif 'ad' in lc and ('spend' in lc or 'amount' in lc):
        col_map['adspend'] = c
    elif 'conversion' in lc:
        col_map['conversions'] = c

# Update expected_cols with discovered names
for k in expected_cols.keys():
    expected_cols[k] = col_map.get(k, None)

print('Mapped columns:', expected_cols)

# Require revenue and at least some features
if expected_cols['revenue'] is None:
    raise ValueError('Could not find a Revenue column in the dataset. Please ensure a column with revenue exists.')

# Parse date
if expected_cols['date']:
    try:
        data[expected_cols['date']] = pd.to_datetime(data[expected_cols['date']])
    except Exception:
        # ignore parsing failure
        pass
    today = pd.Timestamp.today()
    data['Reservation_period_years'] = ((today - pd.to_datetime(data[expected_cols['date']])).dt.days / 365).round(2)
else:
    # if no date provided, fill with zeros
    data['Reservation_period_years'] = 0.0

# Select or create feature columns
# Provide safe defaults for missing columns
if expected_cols['adspend'] and expected_cols['adspend'] in data.columns:
    data['AdSpend'] = pd.to_numeric(data[expected_cols['adspend']], errors='coerce').fillna(0.0)
else:
    data['AdSpend'] = 0.0

if expected_cols['conversions'] and expected_cols['conversions'] in data.columns:
    data['Conversions'] = pd.to_numeric(data[expected_cols['conversions']], errors='coerce').fillna(0).astype(int)
else:
    data['Conversions'] = 0

# Map categorical columns with safe fallbacks
# ServiceType
if expected_cols['servicetype'] and expected_cols['servicetype'] in data.columns:
    data['ServiceType_raw'] = data[expected_cols['servicetype']].astype(str)
else:
    data['ServiceType_raw'] = 'Basic'

# Channel
if expected_cols['channel'] and expected_cols['channel'] in data.columns:
    data['Channel_raw'] = data[expected_cols['channel']].astype(str)
else:
    data['Channel_raw'] = 'Website'

# TimeOfDay
if expected_cols['timeofday'] and expected_cols['timeofday'] in data.columns:
    data['TimeOfDay_raw'] = data[expected_cols['timeofday']].astype(str)
else:
    data['TimeOfDay_raw'] = 'Morning'

# CustomerType
if expected_cols['customertype'] and expected_cols['customertype'] in data.columns:
    data['CustomerType_raw'] = data[expected_cols['customertype']].astype(str)
else:
    data['CustomerType_raw'] = 'New'

# Target
data['Revenue'] = pd.to_numeric(data[expected_cols['revenue']], errors='coerce')

# Drop rows without revenue
data = data.dropna(subset=['Revenue']).reset_index(drop=True)
print('After dropping rows with no revenue:', data.shape)

# -----------------------------
# 3. Encoding (ordinal mapping)
# -----------------------------
print('\n[3] Encoding categorical features...')
# ServiceType mapping - common tiers
service_map = {k: i for i, k in enumerate(['Basic', 'Luxury', 'Premium'])}
# If dataset contains other names, create a dynamic map
unique_services = data['ServiceType_raw'].unique().tolist()
for s in unique_services:
    if s not in service_map:
        service_map[s] = max(service_map.values()) + 1

channel_defaults = ['Instagram', 'Referral', 'Walk-in', 'Website']
channel_map = {k: i for i, k in enumerate(channel_defaults)}
unique_channels = data['Channel_raw'].unique().tolist()
for ch in unique_channels:
    if ch not in channel_map:
        channel_map[ch] = max(channel_map.values()) + 1

timeofday_defaults = ['Morning', 'Afternoon', 'Evening', 'Night']
time_map = {k: i for i, k in enumerate(timeofday_defaults)}
unique_times = data['TimeOfDay_raw'].unique().tolist()
for t in unique_times:
    if t not in time_map:
        time_map[t] = max(time_map.values()) + 1

customer_map = {'New': 0, 'Returning': 1}
unique_customers = data['CustomerType_raw'].unique().tolist()
for c in unique_customers:
    if c not in customer_map:
        customer_map[c] = max(customer_map.values()) + 1

# Apply maps
data['ServiceType'] = data['ServiceType_raw'].map(service_map)
data['Channel'] = data['Channel_raw'].map(channel_map)
data['TimeOfDay'] = data['TimeOfDay_raw'].map(time_map)
data['CustomerType'] = data['CustomerType_raw'].map(customer_map)

# -----------------------------
# 4. Feature selection
# -----------------------------
features = ['TimeOfDay', 'AdSpend', 'Conversions', 'ServiceType', 'Channel', 'CustomerType', 'Reservation_period_years']
# Keep only existing features
features = [f for f in features if f in data.columns]

X = data[features].copy()
y = data['Revenue'].copy()

print('Features used:', features)

# -----------------------------
# 5. Train/Test split & Scaling
# -----------------------------
print('\n[4] Splitting and scaling...')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6. XGBoost model training
# -----------------------------
print('\n[5] Training XGBoost model...')
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror'
)
model.fit(X_train_scaled, y_train,
          eval_set=[(X_test_scaled, y_test)],
          early_stopping_rounds=20,
          verbose=False)

# -----------------------------
# 7. Evaluation
# -----------------------------
print('\n[6] Evaluation...')
train_pred = model.predict(X_train_scaled)
test_pred = model.predict(X_test_scaled)

r2_train = r2_score(y_train, train_pred)
r2_test = r2_score(y_test, test_pred)
mae_train = mean_absolute_error(y_train, train_pred)
mae_test = mean_absolute_error(y_test, test_pred)
mse_train = mean_squared_error(y_train, train_pred)
mse_test = mean_squared_error(y_test, test_pred)

print(f'R2 (Train): {r2_train:.4f}   |  R2 (Test): {r2_test:.4f}')
print(f'MAE (Test): {mae_test:.2f}   |  MSE (Test): {mse_test:.2f}')

# Save metrics
metrics = {
    'r2_train': r2_train,
    'r2_test': r2_test,
    'mae_test': mae_test,
    'mse_test': mse_test
}
pd.Series(metrics).to_csv(os.path.join(OUTPUT_DIR, 'metrics_radiant.csv'))

# -----------------------------
# 8. Save model, scaler, features
# -----------------------------
print('\n[7] Saving model, scaler, and features...')
joblib.dump(model, os.path.join(OUTPUT_DIR, 'radiant_model_xgb.pkl'))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'radiant_scaler.pkl'))
joblib.dump(features, os.path.join(OUTPUT_DIR, 'radiant_features.pkl'))
print('Saved to folder:', OUTPUT_DIR)

# -----------------------------
# 9. Plots & Feature importances
# -----------------------------
print('\n[8] Creating plots...')
plt.figure(figsize=(8,6))
plt.scatter(y_test, test_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('True Revenue')
plt.ylabel('Predicted Revenue')
plt.title(f'Radiant Glow - Predictions (R2 test: {r2_test:.4f})')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions_scatter.png'), dpi=300)
plt.close()

# Feature importance (XGBoost gain)
try:
    importances = model.feature_importances_
    fi = pd.Series(importances, index=features).sort_values(ascending=False)
    plt.figure(figsize=(8,5))
    fi.plot(kind='bar')
    plt.title('Feature Importances')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importances.png'), dpi=300)
    plt.close()
except Exception:
    pass

# Save a small sample of processed dataset for verification
data_sample = pd.concat([X, y], axis=1).head(200)
data_sample.to_csv(os.path.join(OUTPUT_DIR, 'processed_sample.csv'), index=False)

print('\nAll done. Outputs available in folder:', OUTPUT_DIR)
print('Files:')
for f in os.listdir(OUTPUT_DIR):
    print('-', f)

# End of script
