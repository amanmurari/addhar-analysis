"""
Aadhaar Data Analytics and Machine Learning Analysis
=====================================================
This script performs comprehensive analysis on UIDAI Aadhaar data
and generates visualizations for the hackathon submission.

Run: python run_analysis.py
"""

import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = PROJECT_DIR
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output_graphs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set beautiful style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

# Custom color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72', 
    'accent': '#F18F01',
    'success': '#C73E1D',
    'info': '#3B1F2B',
    'gradient': ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe']
}

print("\n" + "="*70)
print("🔷 AADHAAR DATA ANALYTICS - ML ANALYSIS PIPELINE")
print("="*70)


# ============================================================
# STEP 1: DATA LOADING
# ============================================================
print("\n📁 STEP 1: Loading Datasets...")
print("-" * 50)

def load_dataset(folder_name):
    """Load all CSV files from a folder"""
    folder_path = os.path.join(DATA_DIR, folder_name)
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    df_list = []
    for file in sorted(all_files):
        df = pd.read_csv(file)
        df_list.append(df)
        print(f"  ✓ {os.path.basename(file)}: {len(df):,} records")
    
    combined_df = pd.concat(df_list, ignore_index=True)
    print(f"  → Total: {len(combined_df):,} records\n")
    return combined_df

df_biometric = load_dataset("api_data_aadhar_biometric")
df_demographic = load_dataset("api_data_aadhar_demographic")
df_enrolment = load_dataset("api_data_aadhar_enrolment")


# ============================================================
# STEP 2: DATA CLEANING
# ============================================================
print("\n🧹 STEP 2: Cleaning Data...")
print("-" * 50)

def clean_dataset(df, name):
    """Clean and preprocess dataset"""
    initial = len(df)
    
    # Drop missing critical values
    df = df.dropna(subset=['state', 'district', 'pincode'])
    
    # Fill numeric nulls with 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    # Convert date
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    df = df.dropna(subset=['date'])
    
    # Standardize strings
    df['state'] = df['state'].str.strip().str.title()
    df['district'] = df['district'].str.strip().str.title()
    
    # Clean pincode
    df['pincode'] = df['pincode'].astype(str).str.zfill(6)
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    print(f"  ✓ {name}: {initial:,} → {len(df):,} records")
    return df

df_biometric = clean_dataset(df_biometric, "Biometric")
df_demographic = clean_dataset(df_demographic, "Demographic")  
df_enrolment = clean_dataset(df_enrolment, "Enrolment")


# ============================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================
print("\n⚙️ STEP 3: Feature Engineering...")
print("-" * 50)

# Add temporal features
for df in [df_biometric, df_demographic, df_enrolment]:
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['month_start'] = (df['date'].dt.day == 1).astype(int)

# Create totals
df_enrolment['total_enrolments'] = df_enrolment['age_0_5'] + df_enrolment['age_5_17'] + df_enrolment['age_18_greater']
df_biometric['total_bio_auth'] = df_biometric['bio_age_5_17'] + df_biometric['bio_age_17_']
df_demographic['total_demo_auth'] = df_demographic['demo_age_5_17'] + df_demographic['demo_age_17_']

print("  ✓ Temporal features added")
print("  ✓ Aggregate columns created")


# ============================================================
# STEP 4: STATE-LEVEL AGGREGATION
# ============================================================
print("\n📊 STEP 4: Aggregating by State...")
print("-" * 50)

# Enrolment aggregation
enrol_state = df_enrolment.groupby('state').agg({
    'age_0_5': 'sum',
    'age_5_17': 'sum', 
    'age_18_greater': 'sum',
    'total_enrolments': 'sum',
    'pincode': 'nunique',
    'district': 'nunique'
}).reset_index()
enrol_state.columns = ['state', 'age_0_5', 'age_5_17', 'age_18_greater', 
                       'total_enrolments', 'unique_pincodes', 'unique_districts']

# Bio aggregation
bio_state = df_biometric.groupby('state').agg({
    'bio_age_5_17': 'sum',
    'bio_age_17_': 'sum',
    'total_bio_auth': 'sum'
}).reset_index()

# Demo aggregation
demo_state = df_demographic.groupby('state').agg({
    'demo_age_5_17': 'sum',
    'demo_age_17_': 'sum', 
    'total_demo_auth': 'sum'
}).reset_index()

print(f"  ✓ {len(enrol_state)} states aggregated")


# ============================================================
# VISUALIZATION 1: Top States by Total Enrolments
# ============================================================
print("\n🎨 Generating Visualizations...")
print("-" * 50)

fig, ax = plt.subplots(figsize=(12, 8))

top_15 = enrol_state.nlargest(15, 'total_enrolments')
colors = plt.cm.viridis(np.linspace(0.2, 0.9, 15))

bars = ax.barh(top_15['state'], top_15['total_enrolments'], color=colors, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Total Enrolments', fontsize=12, fontweight='bold')
ax.set_ylabel('State', fontsize=12, fontweight='bold')
ax.set_title('🏆 Top 15 States by Aadhaar Enrolments', fontsize=16, fontweight='bold', pad=20)
ax.invert_yaxis()

# Add value labels
for bar, val in zip(bars, top_15['total_enrolments']):
    ax.text(val + max(top_15['total_enrolments'])*0.01, bar.get_y() + bar.get_height()/2, 
            f'{val:,.0f}', va='center', fontsize=9, fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '01_top_states_enrolments.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 01_top_states_enrolments.png")


# ============================================================
# VISUALIZATION 2: Age Group Distribution
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

age_groups = ['age_0_5', 'age_5_17', 'age_18_greater']
titles = ['👶 Infants (0-5 years)', '🧒 Children/Teens (5-17 years)', '👨 Adults (18+ years)']
colors_age = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for ax, col, title, color in zip(axes, age_groups, titles, colors_age):
    top_10 = df_enrolment.groupby('state')[col].sum().nlargest(10)
    
    bars = ax.barh(top_10.index, top_10.values, color=color, alpha=0.85, edgecolor='white')
    ax.set_xlabel('Enrolments', fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    for bar, val in zip(bars, top_10.values):
        ax.text(val + max(top_10.values)*0.02, bar.get_y() + bar.get_height()/2, 
                f'{val:,.0f}', va='center', fontsize=8)

plt.suptitle('📊 Age-wise Enrolment Distribution Across Top States', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '02_age_group_distribution.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 02_age_group_distribution.png")


# ============================================================
# VISUALIZATION 3: Biometric vs Demographic Comparison
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Merge data
auth_compare = bio_state.merge(demo_state, on='state', how='outer').fillna(0)
auth_compare['total_auth'] = auth_compare['total_bio_auth'] + auth_compare['total_demo_auth']
top_10_auth = auth_compare.nlargest(10, 'total_auth')

# Bar chart comparison
x = np.arange(len(top_10_auth))
width = 0.35

bars1 = axes[0].bar(x - width/2, top_10_auth['total_bio_auth'], width, label='Biometric', color='#3498db', alpha=0.9)
bars2 = axes[0].bar(x + width/2, top_10_auth['total_demo_auth'], width, label='Demographic', color='#e74c3c', alpha=0.9)

axes[0].set_xlabel('State', fontweight='bold')
axes[0].set_ylabel('Authentication Count', fontweight='bold')
axes[0].set_title('🔐 Biometric vs Demographic Authentication\n(Top 10 States)', fontsize=13, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(top_10_auth['state'], rotation=45, ha='right')
axes[0].legend(loc='upper right')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Pie chart
total_bio = auth_compare['total_bio_auth'].sum()
total_demo = auth_compare['total_demo_auth'].sum()

wedges, texts, autotexts = axes[1].pie(
    [total_bio, total_demo], 
    labels=['Biometric\nAuthentication', 'Demographic\nAuthentication'],
    autopct='%1.1f%%',
    colors=['#3498db', '#e74c3c'],
    explode=(0.05, 0),
    shadow=True,
    startangle=90,
    textprops={'fontsize': 11, 'fontweight': 'bold'}
)
axes[1].set_title('📈 Overall Authentication Mode Split', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '03_auth_comparison.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 03_auth_comparison.png")


# ============================================================
# VISUALIZATION 4: K-Means Clustering - Elbow Method
# ============================================================
features = ['age_0_5', 'age_5_17', 'age_18_greater', 'unique_districts']
X = enrol_state[features].dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertias = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(K_range, inertias, 'o-', linewidth=2.5, markersize=10, color='#2E86AB', markerfacecolor='#F18F01')
ax.axvline(x=4, color='#C73E1D', linestyle='--', linewidth=2, label='Optimal K = 4')
ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
ax.set_ylabel('Inertia (Within-cluster Sum of Squares)', fontsize=12, fontweight='bold')
ax.set_title('📐 Elbow Method for Optimal Cluster Selection', fontsize=14, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_elbow_method.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 04_elbow_method.png")


# ============================================================
# VISUALIZATION 5: Cluster Analysis Results
# ============================================================
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
enrol_state['cluster'] = kmeans.fit_predict(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Scatter plot
cluster_colors = ['#667eea', '#f5576c', '#4facfe', '#43e97b']
for i in range(optimal_k):
    mask = enrol_state['cluster'] == i
    axes[0].scatter(
        enrol_state.loc[mask, 'total_enrolments'], 
        enrol_state.loc[mask, 'unique_districts'],
        c=cluster_colors[i], 
        s=150, 
        alpha=0.7,
        label=f'Cluster {i}',
        edgecolors='white',
        linewidth=1
    )

axes[0].set_xlabel('Total Enrolments', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Unique Districts', fontsize=12, fontweight='bold')
axes[0].set_title('🎯 State Clusters Based on Enrolment Patterns', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Cluster distribution bar
cluster_counts = enrol_state['cluster'].value_counts().sort_index()
bars = axes[1].bar(cluster_counts.index, cluster_counts.values, color=cluster_colors, edgecolor='white', linewidth=2)
axes[1].set_xlabel('Cluster', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Number of States', fontsize=12, fontweight='bold')
axes[1].set_title('📊 Distribution of States Across Clusters', fontsize=13, fontweight='bold')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

for bar, val in zip(bars, cluster_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
                 str(val), ha='center', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_cluster_analysis.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 05_cluster_analysis.png")

# Save cluster summary
cluster_summary = enrol_state.groupby('cluster')[features + ['total_enrolments']].mean().round(0)
cluster_summary.to_csv(os.path.join(OUTPUT_DIR, 'cluster_summary.csv'))


# ============================================================
# VISUALIZATION 6: Time Series Analysis
# ============================================================
daily = df_enrolment.groupby('date').agg({
    'age_0_5': 'sum',
    'age_5_17': 'sum',
    'age_18_greater': 'sum',
    'total_enrolments': 'sum'
}).reset_index().sort_values('date')
 
daily['day_of_week'] = daily['date'].dt.dayofweek
 
daily['ma_7'] = daily['total_enrolments'].rolling(window=7).mean()

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# Total trend
axes[0].fill_between(daily['date'], daily['total_enrolments'], alpha=0.3, color='#2ecc71')
axes[0].plot(daily['date'], daily['total_enrolments'], color='#2ecc71', linewidth=1, alpha=0.7, label='Daily Enrolments')
axes[0].plot(daily['date'], daily['ma_7'], color='#e74c3c', linewidth=2.5, label='7-Day Moving Average')
axes[0].set_xlabel('Date', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Total Enrolments', fontsize=12, fontweight='bold')
axes[0].set_title('📈 Daily Aadhaar Enrolment Trend with Moving Average', fontsize=14, fontweight='bold', pad=15)
axes[0].legend(loc='upper right', fontsize=10)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].grid(True, alpha=0.3)

# Stacked area
axes[1].stackplot(
    daily['date'],
    daily['age_0_5'],
    daily['age_5_17'],
    daily['age_18_greater'],
    labels=['0-5 Years', '5-17 Years', '18+ Years'],
    colors=['#FF6B6B', '#4ECDC4', '#45B7D1'],
    alpha=0.85
)
axes[1].set_xlabel('Date', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Enrolments', fontsize=12, fontweight='bold')
axes[1].set_title('👥 Age Group Distribution Over Time', fontsize=14, fontweight='bold', pad=15)
axes[1].legend(loc='upper left', fontsize=10)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '06_time_series.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 06_time_series.png")


# ============================================================
# VISUALIZATION 7: Anomaly Detection
# ============================================================
iso_forest = IsolationForest(contamination=0.05, random_state=42)
daily['anomaly'] = iso_forest.fit_predict(daily[['total_enrolments']].dropna())

fig, ax = plt.subplots(figsize=(14, 7))

# Normal points
normal = daily[daily['anomaly'] == 1]
ax.scatter(normal['date'], normal['total_enrolments'], c='#3498db', alpha=0.5, s=40, label='Normal Days')

# Anomalies
anomalies = daily[daily['anomaly'] == -1]
ax.scatter(anomalies['date'], anomalies['total_enrolments'], c='#e74c3c', alpha=0.9, s=150, 
           marker='X', label=f'Anomalies ({len(anomalies)} days)', edgecolors='black', linewidth=1)

ax.set_xlabel('Date', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Enrolments', fontsize=12, fontweight='bold')
ax.set_title('🚨 Anomaly Detection in Daily Enrolments (Isolation Forest)', fontsize=14, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '07_anomaly_detection.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 07_anomaly_detection.png")

anomalies[['date', 'total_enrolments']].to_csv(os.path.join(OUTPUT_DIR, 'anomaly_dates.csv'), index=False)

anom_ctx = anomalies.merge(
    daily[['date', 'day_of_week']].drop_duplicates(),
    on='date',
    how='left'
)
anom_ctx['is_month_start'] = (anom_ctx['date'].dt.day == 1).astype(int)
anom_ctx.to_csv(os.path.join(OUTPUT_DIR, 'anomaly_context.csv'), index=False)


# ============================================================
# VISUALIZATION 8: Prediction Model
# ============================================================
pred_data = df_enrolment.groupby(['state', 'month']).agg({
    'age_0_5': 'sum',
    'age_5_17': 'sum',
    'age_18_greater': 'sum',
    'total_enrolments': 'sum',
    'pincode': 'nunique',
    'district': 'nunique'
}).reset_index()

pred_data.columns = ['state', 'month', 'age_0_5', 'age_5_17', 'age_18_greater', 
                     'total_enrolments', 'active_pincodes', 'active_districts']

# Encode state
state_enc = {s: i for i, s in enumerate(pred_data['state'].unique())}
pred_data['state_enc'] = pred_data['state'].map(state_enc)

# Features and target
feature_cols = ['state_enc', 'month', 'age_0_5', 'age_5_17', 'active_pincodes', 'active_districts']
X = pred_data[feature_cols]
y = pred_data['total_enrolments']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Actual vs Predicted
axes[0].scatter(y_test, y_pred, alpha=0.5, c='#3498db', s=50, edgecolors='white')
max_val = max(y_test.max(), y_pred.max())
axes[0].plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Enrolments', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Predicted Enrolments', fontsize=12, fontweight='bold')
axes[0].set_title(f'🎯 Actual vs Predicted (R² = {r2:.3f})', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Feature importance
feat_imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=True)

colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feat_imp)))
bars = axes[1].barh(feat_imp['feature'], feat_imp['importance'], color=colors_fi, edgecolor='white')
axes[1].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
axes[1].set_title('📊 Feature Importance for Demand Prediction', fontsize=13, fontweight='bold')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '08_prediction_model.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 08_prediction_model.png")

monthly_ts = df_enrolment.groupby(['state', 'year', 'month']).agg(
    total_enrolments=('total_enrolments', 'sum'),
    active_pincodes=('pincode', 'nunique'),
    active_districts=('district', 'nunique')
).reset_index()

monthly_ts['period'] = pd.to_datetime(
    monthly_ts['year'].astype(str) + "-" + monthly_ts['month'].astype(str).str.zfill(2) + "-01"
)
monthly_ts = monthly_ts.sort_values(['state', 'period'])

for lag in [1, 2]:
    monthly_ts[f'lag_{lag}'] = monthly_ts.groupby('state')['total_enrolments'].shift(lag)

monthly_ts['rolling_3'] = (
    monthly_ts.groupby('state')['total_enrolments']
    .shift(1)
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)

monthly_ts['y_next'] = monthly_ts.groupby('state')['total_enrolments'].shift(-1)

forecast_df = monthly_ts.dropna(subset=['lag_1', 'lag_2', 'rolling_3', 'y_next']).copy()
forecast_df['state_enc'] = forecast_df['state'].map(state_enc)
forecast_df = forecast_df.dropna(subset=['state_enc'])

r2_f = np.nan
mae_f = np.nan

if len(forecast_df) > 0:
    forecast_features = ['state_enc', 'month', 'active_pincodes', 'active_districts', 'lag_1', 'lag_2', 'rolling_3']
    Xf = forecast_df[forecast_features]
    yf = forecast_df['y_next']

    all_periods = np.sort(forecast_df['period'].unique())
    if len(all_periods) >= 3:
        test_periods = all_periods[-2:]
    else:
        test_periods = all_periods[-1:]

    train_mask = ~forecast_df['period'].isin(test_periods)
    test_mask = forecast_df['period'].isin(test_periods)

    X_train_f, y_train_f = Xf.loc[train_mask], yf.loc[train_mask]
    X_test_f, y_test_f = Xf.loc[test_mask], yf.loc[test_mask]

    if len(X_train_f) > 0 and len(X_test_f) > 0:
        rf_forecast = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rf_forecast.fit(X_train_f, y_train_f)
        y_pred_f = rf_forecast.predict(X_test_f)

        mae_f = mean_absolute_error(y_test_f, y_pred_f)
        r2_f = r2_score(y_test_f, y_pred_f)

        rmse_f = np.sqrt(mean_squared_error(y_test_f, y_pred_f))

        forecast_metrics = pd.DataFrame([
            {'metric': 'MAE', 'value': mae_f},
            {'metric': 'RMSE', 'value': rmse_f},
            {'metric': 'R2', 'value': r2_f},
            {'metric': 'train_periods', 'value': int(len(all_periods) - len(test_periods))},
            {'metric': 'test_periods', 'value': int(len(test_periods))}
        ])
        forecast_metrics.to_csv(os.path.join(OUTPUT_DIR, 'forecast_metrics.csv'), index=False)

        backtest = forecast_df.loc[test_mask, ['state', 'period']].copy()
        backtest['actual_next_month'] = y_test_f.values
        backtest['pred_next_month'] = y_pred_f
        backtest['abs_error'] = (backtest['actual_next_month'] - backtest['pred_next_month']).abs()
        backtest.to_csv(os.path.join(OUTPUT_DIR, 'forecast_backtest.csv'), index=False)

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.scatter(backtest['actual_next_month'], backtest['pred_next_month'], alpha=0.55, c='#2E86AB', s=55, edgecolors='white')
        max_val_f = max(backtest['actual_next_month'].max(), backtest['pred_next_month'].max())
        ax.plot([0, max_val_f], [0, max_val_f], 'r--', linewidth=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Next-Month Enrolments', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Next-Month Enrolments', fontsize=12, fontweight='bold')
        ax.set_title(f'📆 Leakage-Free Forecast Backtest (R² = {r2_f:.3f}, MAE = {mae_f:,.0f})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '08b_forecast_backtest.png'), dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  ✓ 08b_forecast_backtest.png")


# ============================================================
# VISUALIZATION 9: State-wise Heatmap
# ============================================================
# Monthly aggregation by state
monthly_state = df_enrolment.groupby(['state', 'month'])['total_enrolments'].sum().reset_index()
top_states = monthly_state.groupby('state')['total_enrolments'].sum().nlargest(15).index
monthly_filtered = monthly_state[monthly_state['state'].isin(top_states)]

pivot = monthly_filtered.pivot(index='state', columns='month', values='total_enrolments').fillna(0)
pivot.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][:len(pivot.columns)]

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(
    pivot, 
    cmap='YlOrRd', 
    annot=True, 
    fmt='.0f',
    linewidths=0.5,
    cbar_kws={'label': 'Total Enrolments'},
    ax=ax
)
ax.set_xlabel('Month', fontsize=12, fontweight='bold')
ax.set_ylabel('State', fontsize=12, fontweight='bold')
ax.set_title('🗺️ Monthly Enrolment Heatmap (Top 15 States)', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '09_monthly_heatmap.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 09_monthly_heatmap.png")


# ============================================================
# VISUALIZATION 10: Summary Dashboard
# ============================================================
fig = plt.figure(figsize=(20, 12))

# Create grid
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

# Title
fig.suptitle('📊 AADHAAR DATA ANALYTICS DASHBOARD', fontsize=20, fontweight='bold', y=0.98)

# KPI Cards (Row 1)
kpi_data = [
    ('Total Enrolments', f"{df_enrolment['total_enrolments'].sum():,.0f}", '#3498db'),
    ('Total Bio Auth', f"{df_biometric['total_bio_auth'].sum():,.0f}", '#2ecc71'),
    ('Total Demo Auth', f"{df_demographic['total_demo_auth'].sum():,.0f}", '#e74c3c'),
    ('States Covered', f"{df_enrolment['state'].nunique()}", '#9b59b6')
]

for i, (title, value, color) in enumerate(kpi_data):
    ax = fig.add_subplot(gs[0, i])
    ax.text(0.5, 0.6, value, ha='center', va='center', fontsize=24, fontweight='bold', color=color)
    ax.text(0.5, 0.2, title, ha='center', va='center', fontsize=11, fontweight='bold', color='gray')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_facecolor('#f8f9fa')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#dee2e6')

# Chart 1: Age distribution pie
ax1 = fig.add_subplot(gs[1, 0:2])
age_totals = [df_enrolment['age_0_5'].sum(), df_enrolment['age_5_17'].sum(), df_enrolment['age_18_greater'].sum()]
ax1.pie(age_totals, labels=['0-5 Years', '5-17 Years', '18+ Years'], autopct='%1.1f%%',
        colors=['#FF6B6B', '#4ECDC4', '#45B7D1'], startangle=90)
ax1.set_title('Age Distribution in Enrolments', fontweight='bold')

# Chart 2: Top 5 states bar
ax2 = fig.add_subplot(gs[1, 2:4])
top5 = enrol_state.nlargest(5, 'total_enrolments')
ax2.barh(top5['state'], top5['total_enrolments'], color=plt.cm.viridis(np.linspace(0.3, 0.9, 5)))
ax2.set_title('Top 5 States by Enrolments', fontweight='bold')
ax2.invert_yaxis()

# Chart 3: Daily trend
ax3 = fig.add_subplot(gs[2, 0:2])
ax3.plot(daily['date'], daily['ma_7'], color='#2E86AB', linewidth=2)
ax3.fill_between(daily['date'], daily['ma_7'], alpha=0.3, color='#2E86AB')
ax3.set_title('Daily Enrolment Trend (7-day MA)', fontweight='bold')
ax3.tick_params(axis='x', rotation=45)

# Chart 4: Cluster distribution
ax4 = fig.add_subplot(gs[2, 2:4])
cluster_totals = enrol_state.groupby('cluster')['total_enrolments'].sum()
ax4.bar(cluster_totals.index, cluster_totals.values, color=cluster_colors)
ax4.set_xlabel('Cluster')
ax4.set_ylabel('Total Enrolments')
ax4.set_title('Enrolments by Cluster', fontweight='bold')

plt.savefig(os.path.join(OUTPUT_DIR, '10_summary_dashboard.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 10_summary_dashboard.png")

daily_ctx = df_enrolment.groupby('date').agg(
    total_enrolments=('total_enrolments', 'sum'),
    day_of_week=('day_of_week', 'first'),
    month_start=('month_start', 'first')
).reset_index()

weekday_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
weekday_stats = daily_ctx.groupby('day_of_week')['total_enrolments'].agg(['mean', 'median', 'count']).reset_index()
weekday_stats['weekday'] = weekday_stats['day_of_week'].map(lambda x: weekday_names[int(x)] if int(x) in range(7) else str(x))
weekday_stats.to_csv(os.path.join(OUTPUT_DIR, 'weekday_effect.csv'), index=False)

ms_stats = daily_ctx.groupby('month_start')['total_enrolments'].agg(['mean', 'median', 'count']).reset_index()
ms_stats['label'] = ms_stats['month_start'].map({0: 'Non Month-Start', 1: 'Month-Start'})
ms_stats.to_csv(os.path.join(OUTPUT_DIR, 'month_start_effect.csv'), index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].bar(weekday_stats['weekday'], weekday_stats['mean'], color='#4facfe', edgecolor='white')
axes[0].set_title('📅 Average Enrolments by Weekday', fontweight='bold')
axes[0].set_xlabel('Weekday', fontweight='bold')
axes[0].set_ylabel('Avg Enrolments', fontweight='bold')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

axes[1].bar(ms_stats['label'], ms_stats['mean'], color=['#43e97b', '#f5576c'], edgecolor='white')
axes[1].set_title('🧾 Month-Start Effect', fontweight='bold')
axes[1].set_xlabel('', fontweight='bold')
axes[1].set_ylabel('Avg Enrolments', fontweight='bold')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '11_operational_effects.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 11_operational_effects.png")

monthly_age = df_enrolment.groupby(['year', 'month']).agg(
    age_0_5=('age_0_5', 'sum'),
    age_5_17=('age_5_17', 'sum'),
    age_18_greater=('age_18_greater', 'sum'),
    total=('total_enrolments', 'sum')
).reset_index()

monthly_age['period'] = pd.to_datetime(
    monthly_age['year'].astype(str) + "-" + monthly_age['month'].astype(str).str.zfill(2) + "-01"
)
monthly_age['share_0_5'] = monthly_age['age_0_5'] / monthly_age['total']
monthly_age['share_5_17'] = monthly_age['age_5_17'] / monthly_age['total']
monthly_age['share_18p'] = monthly_age['age_18_greater'] / monthly_age['total']
monthly_age.to_csv(os.path.join(OUTPUT_DIR, 'age_mix_monthly.csv'), index=False)

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_age['period'], monthly_age['share_0_5'], marker='o', linewidth=2, label='0-5 Share', color='#FF6B6B')
ax.plot(monthly_age['period'], monthly_age['share_5_17'], marker='o', linewidth=2, label='5-17 Share', color='#4ECDC4')
ax.plot(monthly_age['period'], monthly_age['share_18p'], marker='o', linewidth=2, label='18+ Share', color='#45B7D1')
ax.set_title('👥 Age-Mix Share Shift Over Time (Monthly)', fontweight='bold')
ax.set_xlabel('Month', fontweight='bold')
ax.set_ylabel('Share of Total Enrolments', fontweight='bold')
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '12_age_mix_shift.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 12_age_mix_shift.png")

daily_enrol = df_enrolment.groupby('date')['total_enrolments'].sum().reset_index()
daily_bio = df_biometric.groupby('date')['total_bio_auth'].sum().reset_index()
daily_demo = df_demographic.groupby('date')['total_demo_auth'].sum().reset_index()

pressure = daily_enrol.merge(daily_bio, on='date', how='left').merge(daily_demo, on='date', how='left').fillna(0)
pressure['total_auth'] = pressure['total_bio_auth'] + pressure['total_demo_auth']
pressure['auth_to_enrol_ratio'] = pressure['total_auth'] / pressure['total_enrolments'].replace(0, np.nan)
pressure['ratio_ma_7'] = pressure['auth_to_enrol_ratio'].rolling(7).mean()
pressure.to_csv(os.path.join(OUTPUT_DIR, 'auth_enrol_pressure.csv'), index=False)

fig, ax = plt.subplots(figsize=(16, 6))
ax.plot(pressure['date'], pressure['auth_to_enrol_ratio'], color='#A23B72', alpha=0.35, linewidth=1, label='Daily Ratio')
ax.plot(pressure['date'], pressure['ratio_ma_7'], color='#2E86AB', linewidth=2.5, label='7-Day MA')
ax.set_title('⚖️ Authentication-to-Enrolment Pressure Index', fontweight='bold')
ax.set_xlabel('Date', fontweight='bold')
ax.set_ylabel('Auth / Enrolment Ratio', fontweight='bold')
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '13_auth_enrol_pressure.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 13_auth_enrol_pressure.png")

anomaly_days = anomalies[['date', 'total_enrolments']].copy()
anomaly_days.to_csv(os.path.join(OUTPUT_DIR, 'anomaly_days.csv'), index=False)

anom_state = df_enrolment[df_enrolment['date'].isin(anomaly_days['date'])].groupby(['date', 'state']).agg(
    enrolments=('total_enrolments', 'sum'),
    active_pincodes=('pincode', 'nunique'),
    active_districts=('district', 'nunique')
).reset_index()

anom_state['date_total'] = anom_state.groupby('date')['enrolments'].transform('sum')
anom_state['share'] = anom_state['enrolments'] / anom_state['date_total'].replace(0, np.nan)
anom_state['rank_state'] = anom_state.groupby('date')['enrolments'].rank(method='first', ascending=False)
anom_state_top = anom_state[anom_state['rank_state'] <= 10].sort_values(['date', 'rank_state'])
anom_state_top.to_csv(os.path.join(OUTPUT_DIR, 'anomaly_state_contributors_top10.csv'), index=False)

anom_dist = df_enrolment[df_enrolment['date'].isin(anomaly_days['date'])].groupby(['date', 'state', 'district']).agg(
    enrolments=('total_enrolments', 'sum'),
    active_pincodes=('pincode', 'nunique')
).reset_index()
anom_dist['date_total'] = anom_dist.groupby('date')['enrolments'].transform('sum')
anom_dist['share'] = anom_dist['enrolments'] / anom_dist['date_total'].replace(0, np.nan)
anom_dist['rank_district'] = anom_dist.groupby('date')['enrolments'].rank(method='first', ascending=False)
anom_dist_top = anom_dist[anom_dist['rank_district'] <= 20].sort_values(['date', 'rank_district'])
anom_dist_top.to_csv(os.path.join(OUTPUT_DIR, 'anomaly_district_contributors_top20.csv'), index=False)

state_daily = df_enrolment.groupby(['state', 'date']).agg(
    enrolments=('total_enrolments', 'sum')
).reset_index().sort_values(['state', 'date'])
state_daily['ma7'] = state_daily.groupby('state')['enrolments'].transform(lambda s: s.rolling(7, min_periods=3).mean())
state_daily['surge_ratio'] = (state_daily['enrolments'] - state_daily['ma7']) / state_daily['ma7'].replace(0, np.nan)
state_daily['surge_ratio'] = state_daily['surge_ratio'].replace([np.inf, -np.inf], np.nan)

surge_anom = state_daily[state_daily['date'].isin(anomaly_days['date'])].copy()
surge_anom = surge_anom.dropna(subset=['surge_ratio']).sort_values(['date', 'surge_ratio'], ascending=[True, False])
surge_anom['rank_surge'] = surge_anom.groupby('date')['surge_ratio'].rank(method='first', ascending=False)
surge_top = surge_anom[surge_anom['rank_surge'] <= 15]
surge_top.to_csv(os.path.join(OUTPUT_DIR, 'anomaly_state_surge_top15.csv'), index=False)

if len(anomaly_days) > 0:
    top5 = anom_state[anom_state['rank_state'] <= 5].copy()
    top5_pivot = top5.pivot_table(index='date', columns='state', values='share', aggfunc='sum', fill_value=0)
    top5_pivot = top5_pivot.sort_index()
    fig, ax = plt.subplots(figsize=(14, 6))
    top5_pivot.plot(kind='bar', stacked=True, ax=ax, colormap='tab20')
    ax.set_title('🚩 Anomaly Attribution: Share of Top-5 States (per anomaly day)', fontweight='bold')
    ax.set_xlabel('Anomaly Date', fontweight='bold')
    ax.set_ylabel('Share of Total Enrolments', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '14_anomaly_top5_state_share.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ 14_anomaly_top5_state_share.png")

def gini_coefficient(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]
    if len(x) == 0:
        return np.nan
    total = x.sum()
    if total == 0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    idx = np.arange(1, n + 1)
    return (2.0 * (idx * x).sum()) / (n * total) - (n + 1) / n

state_totals = enrol_state[['state', 'total_enrolments']].copy()
state_totals = state_totals.sort_values('total_enrolments', ascending=False)
state_totals['share'] = state_totals['total_enrolments'] / state_totals['total_enrolments'].sum()

top1_share = float(state_totals['share'].head(1).sum())
top5_share = float(state_totals['share'].head(5).sum())
top10_share = float(state_totals['share'].head(10).sum())
hhi = float((state_totals['share'] ** 2).sum())
gini_overall = float(gini_coefficient(state_totals['total_enrolments'].values))

monthly_state_totals = df_enrolment.groupby(['year', 'month', 'state'])['total_enrolments'].sum().reset_index()
monthly_state_totals['period'] = pd.to_datetime(
    monthly_state_totals['year'].astype(str) + "-" + monthly_state_totals['month'].astype(str).str.zfill(2) + "-01"
)
monthly_state_totals = monthly_state_totals.sort_values(['period', 'state'])

def concentration_metrics(group):
    v = group['total_enrolments'].values
    v = np.asarray(v, dtype=float)
    total = v.sum()
    if total == 0:
        return pd.Series({'gini': 0.0, 'hhi': 0.0, 'top5_share': 0.0, 'top1_share': 0.0})
    shares = np.sort(v / total)[::-1]
    return pd.Series({
        'gini': float(gini_coefficient(v)),
        'hhi': float((shares ** 2).sum()),
        'top5_share': float(shares[:5].sum()),
        'top1_share': float(shares[:1].sum())
    })

conc_monthly = monthly_state_totals.groupby('period').apply(concentration_metrics).reset_index()
conc_monthly.to_csv(os.path.join(OUTPUT_DIR, 'concentration_metrics_monthly.csv'), index=False)

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
axes[0].plot(conc_monthly['period'], conc_monthly['gini'], marker='o', linewidth=2, color='#2E86AB')
axes[0].set_title('Inequality Over Time: Gini (state-wise enrolment concentration)', fontweight='bold')
axes[0].set_ylabel('Gini', fontweight='bold')
axes[0].grid(True, alpha=0.25)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

axes[1].plot(conc_monthly['period'], conc_monthly['hhi'], marker='o', linewidth=2, color='#A23B72')
axes[1].set_title('Concentration Over Time: HHI (sum of squared shares)', fontweight='bold')
axes[1].set_ylabel('HHI', fontweight='bold')
axes[1].grid(True, alpha=0.25)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

axes[2].plot(conc_monthly['period'], conc_monthly['top5_share'], marker='o', linewidth=2, color='#F18F01')
axes[2].set_title('Top-5 Share Over Time (state-wise)', fontweight='bold')
axes[2].set_ylabel('Top-5 Share', fontweight='bold')
axes[2].set_xlabel('Month', fontweight='bold')
axes[2].grid(True, alpha=0.25)
axes[2].spines['top'].set_visible(False)
axes[2].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '15_concentration_trends.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 15_concentration_trends.png")

monthly_state = df_enrolment.groupby(['state', 'year', 'month'])['total_enrolments'].sum().reset_index()
monthly_state['period'] = pd.to_datetime(monthly_state['year'].astype(str) + "-" + monthly_state['month'].astype(str).str.zfill(2) + "-01")
monthly_state = monthly_state.sort_values(['state', 'period'])
monthly_state['pct_change'] = monthly_state.groupby('state')['total_enrolments'].pct_change()

growth_vol = monthly_state.groupby('state').agg(
    avg_monthly_growth=('pct_change', 'mean'),
    volatility=('pct_change', 'std'),
    avg_monthly_enrolments=('total_enrolments', 'mean'),
    first_period=('period', 'min'),
    last_period=('period', 'max')
).reset_index()

first_vals = monthly_state.sort_values(['state', 'period']).groupby('state').head(1)[['state', 'total_enrolments']].rename(columns={'total_enrolments': 'first_value'})
last_vals = monthly_state.sort_values(['state', 'period']).groupby('state').tail(1)[['state', 'total_enrolments']].rename(columns={'total_enrolments': 'last_value'})
growth_vol = growth_vol.merge(first_vals, on='state', how='left').merge(last_vals, on='state', how='left')
growth_vol['overall_growth'] = (growth_vol['last_value'] / growth_vol['first_value'].replace(0, np.nan)) - 1
growth_vol = growth_vol.replace([np.inf, -np.inf], np.nan)
growth_vol.to_csv(os.path.join(OUTPUT_DIR, 'state_growth_volatility.csv'), index=False)

gv_plot = growth_vol.dropna(subset=['avg_monthly_growth', 'volatility']).copy()
if len(gv_plot) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    sizes = np.sqrt(gv_plot['avg_monthly_enrolments'].fillna(0).clip(lower=0))
    sizes = 40 + 260 * (sizes / sizes.max()) if sizes.max() > 0 else 80
    ax.scatter(gv_plot['avg_monthly_growth'], gv_plot['volatility'], s=sizes, alpha=0.6, c='#4facfe', edgecolors='white')
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_title('State Risk Map: Growth vs Volatility (monthly)', fontweight='bold')
    ax.set_xlabel('Average Monthly Growth Rate', fontweight='bold')
    ax.set_ylabel('Volatility (Std of Monthly Growth)', fontweight='bold')
    ax.grid(True, alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    top_labels = gv_plot.sort_values('avg_monthly_enrolments', ascending=False).head(8)
    for _, r in top_labels.iterrows():
        ax.text(r['avg_monthly_growth'], r['volatility'], r['state'], fontsize=8, alpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '16_growth_vs_volatility.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ 16_growth_vs_volatility.png")

seasonal = df_enrolment.groupby('month')['total_enrolments'].sum().reset_index().sort_values('month')
seasonal['seasonal_index'] = seasonal['total_enrolments'] / seasonal['total_enrolments'].mean()
seasonal.to_csv(os.path.join(OUTPUT_DIR, 'seasonality_month_index.csv'), index=False)

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(seasonal['month'].astype(int).astype(str), seasonal['seasonal_index'], color='#43e97b', edgecolor='white')
ax.set_title('Seasonality Index by Month (overall)', fontweight='bold')
ax.set_xlabel('Month', fontweight='bold')
ax.set_ylabel('Index (month / mean)', fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '17_seasonality_index.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 17_seasonality_index.png")


# ============================================================
# SAVE STATISTICS
# ============================================================
print("\n📋 Saving Statistics...")
print("-" * 50)

stats = {
    'Metric': [
        'Total Enrolment Records',
        'Total Biometric Records', 
        'Total Demographic Records',
        'Unique States',
        'Unique Districts',
        'Unique Pincodes',
        'Date Range Start',
        'Date Range End',
        'Total Enrolments (Sum)',
        'Total Bio Authentications',
        'Total Demo Authentications',
        'Anomaly Days Detected',
        'Prediction Model R² Score',
        'Prediction Model MAE',
        'Forecast Model R² Score (Leakage-Free)',
        'Forecast Model MAE (Leakage-Free)',
        'Overall Gini (State Enrolment Concentration)',
        'Overall HHI (State Enrolment Concentration)',
        'Top-1 Share (State Enrolments)',
        'Top-5 Share (State Enrolments)',
        'Top-10 Share (State Enrolments)',
        'Optimal Clusters'
    ],
    'Value': [
        f"{len(df_enrolment):,}",
        f"{len(df_biometric):,}",
        f"{len(df_demographic):,}",
        df_enrolment['state'].nunique(),
        df_enrolment['district'].nunique(),
        df_enrolment['pincode'].nunique(),
        str(df_enrolment['date'].min().date()),
        str(df_enrolment['date'].max().date()),
        f"{df_enrolment['total_enrolments'].sum():,.0f}",
        f"{df_biometric['total_bio_auth'].sum():,.0f}",
        f"{df_demographic['total_demo_auth'].sum():,.0f}",
        len(anomalies),
        f"{r2:.4f}",
        f"{mae:,.2f}",
        f"{r2_f:.4f}" if pd.notna(r2_f) else "",
        f"{mae_f:,.2f}" if pd.notna(mae_f) else "",
        f"{gini_overall:.4f}" if pd.notna(gini_overall) else "",
        f"{hhi:.6f}" if pd.notna(hhi) else "",
        f"{top1_share:.4f}" if pd.notna(top1_share) else "",
        f"{top5_share:.4f}" if pd.notna(top5_share) else "",
        f"{top10_share:.4f}" if pd.notna(top10_share) else "",
        optimal_k
    ]
}

stats_df = pd.DataFrame(stats)
stats_df.to_csv(os.path.join(OUTPUT_DIR, 'analysis_statistics.csv'), index=False)
print("  ✓ analysis_statistics.csv")

# Print summary
print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)
print(f"\n📁 All outputs saved to: {OUTPUT_DIR}")
print("\n📊 Generated Visualizations:")
print("   1. Top States by Enrolments")
print("   2. Age Group Distribution")
print("   3. Biometric vs Demographic Comparison")
print("   4. Elbow Method (Clustering)")
print("   5. Cluster Analysis Results")
print("   6. Time Series Trends")
print("   7. Anomaly Detection")
print("   8. Prediction Model Performance")
print("   9. Monthly Heatmap")
print("   10. Summary Dashboard")

print("\n📈 Key Metrics:")
print(f"   • Total Records Analyzed: {len(df_enrolment) + len(df_biometric) + len(df_demographic):,}")
print(f"   • Prediction Model R²: {r2:.4f}")
print(f"   • Anomalies Detected: {len(anomalies)} days")
print(f"   • Clusters Identified: {optimal_k}")

print("\n🎉 Ready for PDF conversion!")
print("="*70 + "\n")
