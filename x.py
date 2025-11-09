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

for c in data.columns :
    
    print(f'{c} -> {data[c].unique()}')