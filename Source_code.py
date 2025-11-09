# ============================================================
# 1. Importing Libraries
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error as mae, mean_squared_error as mse
import joblib

sns.set(style='whitegrid', palette='muted', font_scale=1.1)

# ============================================================
# 2. Data Loading & Preprocessing
# ============================================================
data = pd.read_csv('Radiant_Glow.csv')

# Try to detect date column automatically
date_col = next((c for c in data.columns if 'date' in c.lower()), None)
if date_col:
    data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
    today = pd.Timestamp.today()
    data['Reservation_period_years'] = ((today - data[date_col]).dt.days / 365).round(2)
    data.drop(columns=[date_col], inplace=True)

data.dropna(inplace=True)
print(f"\nDataset shape: {data.shape}\n")
print(data.head())

# ============================================================
# 3. Exploratory Data Analysis (Visualizations)
# ============================================================

# Revenue distribution
plt.figure(figsize=(10, 6))
sns.histplot(data=data, x='Revenue', kde=True, color='royalblue')
plt.title('Revenue Distribution')
plt.xlabel('Revenue ($)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('Revenue_Distribution.png', dpi=300)

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('Correlation_Heatmap.png', dpi=300)

# Countplots
for col in ['Service', 'Channel', 'Customer Type', 'Time of Day', 'Category']:
    if col in data.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=data, x=col, legend=False, palette='pastel')
        plt.title(f'Distribution of {col}')
        plt.xlabel(col)
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(f'{col}_CountPlot.png', dpi=300)

# Boxplots vs Revenue
for col in ['Service', 'Channel', 'Customer Type', 'Time of Day', 'Category']:
    if col in data.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=data, x=col, y='Revenue', legend=False, palette='Set3')
        plt.title(f'{col} vs Revenue')
        plt.tight_layout()
        plt.savefig(f'{col}_vs_Revenue_Box.png', dpi=300)

# Violinplots
for col in ['Service', 'Channel', 'Customer Type', 'Category']:
    if col in data.columns:
        plt.figure(figsize=(8, 5))
        sns.violinplot(data=data, x=col, y='Revenue', inner='quart', legend=False, palette='muted')
        plt.title(f'{col} vs Revenue (Violin Plot)')
        plt.tight_layout()
        plt.savefig(f'{col}_vs_Revenue_Violin.png', dpi=300)

# Dynamic numeric column detection for pairplot
num_map = {c.lower().replace(" ", ""): c for c in data.columns}
num_cols = []
for key in ['revenue', 'adspend', 'adspend', 'adspend', 'conversions', 'reservation_period_years', 'cost', 'profit']:
    for k, v in num_map.items():
        if key in k:
            num_cols.append(v)
num_cols = list(dict.fromkeys(num_cols))

if len(num_cols) >= 2:
    sns.pairplot(data[num_cols], diag_kind='kde', corner=True)
    plt.suptitle('Pairwise Relationships', y=1.02)
    plt.savefig('Pairplot_Relationships.png', dpi=300)
else:
    print("Skipping pairplot - not enough numeric columns detected.")

# Scatter plots
col_map = {c.lower().replace(" ", ""): c for c in data.columns}
service_col = None
for possible in ['servicetype', 'service']:
    for key, val in col_map.items():
        if possible in key:
            service_col = val
            break
    if service_col:
        break

for col in ['Ad Spend', 'Conversions', 'Reservation_period_years', 'Cost', 'Profit']:
    if col in data.columns:
        plt.figure(figsize=(8, 5))
        if service_col:
            sns.scatterplot(data=data, x=col, y='Revenue', hue=service_col, alpha=0.8)
        else:
            sns.scatterplot(data=data, x=col, y='Revenue', color='royalblue', alpha=0.8)
        plt.title(f'{col} vs Revenue')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'{col}_vs_Revenue.png', dpi=300)

# Outlier boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(data=data.select_dtypes('number'))
plt.title('Outlier Analysis - Numeric Columns')
plt.tight_layout()
plt.savefig('Outlier_Analysis.png', dpi=300)

# ============================================================
# 4. Encoding Categorical Columns (Automatic)
# ============================================================
encoded_data = data.copy()
cat_cols = encoded_data.select_dtypes(include='object').columns.tolist()
print(f"\nDetected categorical columns: {cat_cols}\n")

for col in cat_cols:
    le = LabelEncoder()
    encoded_data[col] = le.fit_transform(encoded_data[col].astype(str))

# ============================================================
# 5. Feature Splitting
# ============================================================
X = encoded_data.drop(columns=['Revenue'])
y = encoded_data['Revenue']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================================================
# 6. Scaling
# ============================================================
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# ============================================================
# 7. Modeling
# ============================================================
gb_model = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=3,
    min_samples_split=4,
    min_samples_leaf=3,
    subsample=0.8,
    random_state=42
)
gb_model.fit(x_train_scaled, y_train)

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42
)
rf_model.fit(x_train, y_train)

# ============================================================
# 8. Evaluation
# ============================================================
models = {'GradientBoosting': gb_model, 'RandomForest': rf_model}
metrics = []

for name, model in models.items():
    y_pred = model.predict(x_test_scaled if name == 'GradientBoosting' else x_test)
    r2 = r2_score(y_test, y_pred)
    m_mae = mae(y_test, y_pred)
    m_mse = mse(y_test, y_pred)
    metrics.append([name, r2, m_mae, m_mse])
    print(f"\n{'='*60}")
    print(f"Model: {name}")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {m_mae:.2f}")
    print(f"MSE: {m_mse:.2f}")
    print(f"{'='*60}")

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, color='royalblue', alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title(f'{name} Predictions (R2={r2:.3f})')
    plt.xlabel('True Revenue')
    plt.ylabel('Predicted Revenue')
    plt.tight_layout()
    plt.savefig(f'{name}_Prediction_Scatter.png', dpi=300)

metrics_df = pd.DataFrame(metrics, columns=['Model', 'R2', 'MAE', 'MSE'])
metrics_df.to_csv('Model_Performance.csv', index=False)

# ============================================================
# 9. Save Models & Scaler
# ============================================================
best_model = max(models.items(), key=lambda kv: r2_score(y_test, kv[1].predict(x_test_scaled if kv[0]=='GradientBoosting' else x_test)))[1]
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'features.pkl')

print("\nAll models trained and visualizations saved successfully!")
print("=" * 60)
data.info()