"""
House Price Prediction - Complete ML Pipeline
=============================================
Covers: EDA → Preprocessing → Feature Engineering → Modeling → Evaluation
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import pickle
import os

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

PLOTS_DIR = '/home/claude/house_price_prediction/plots'
MODELS_DIR = '/home/claude/house_price_prediction/models'
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

PALETTE = {
    'primary':   '#378ADD',
    'success':   '#1D9E75',
    'warning':   '#BA7517',
    'danger':    '#D85A30',
    'purple':    '#7F77DD',
    'grid':      '#E8E8E4',
    'text':      '#2C2C2A',
    'muted':     '#888780',
}

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'axes.spines.left': False,
    'axes.spines.bottom':False,
    'axes.grid':        True,
    'grid.color':       PALETTE['grid'],
    'grid.linewidth':   0.6,
    'font.family':      'DejaVu Sans',
    'text.color':       PALETTE['text'],
    'axes.labelcolor':  PALETTE['muted'],
    'xtick.color':      PALETTE['muted'],
    'ytick.color':      PALETTE['muted'],
    'xtick.labelsize':  9,
    'ytick.labelsize':  9,
    'axes.labelsize':   10,
    'axes.titlesize':   12,
    'axes.titleweight': 'bold',
})

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
print("=" * 55)
print("  HOUSE PRICE PREDICTION — ML PIPELINE")
print("=" * 55)

df = pd.read_csv('/home/claude/house_price_prediction/data/house_data.csv')
print(f"\n[1] Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head().to_string())
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nBasic stats (sale_price):")
print(df['sale_price'].describe().to_string())


# ─────────────────────────────────────────
# 2. EDA — PLOT 1: Overview dashboard
# ─────────────────────────────────────────
print("\n[2] Generating EDA plots...")

fig = plt.figure(figsize=(16, 12))
fig.suptitle('Exploratory Data Analysis — House Price Dataset', fontsize=15, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Price distribution
ax1 = fig.add_subplot(gs[0, :2])
ax1.hist(df['sale_price'] / 1e3, bins=45, color=PALETTE['primary'], alpha=0.85, edgecolor='white', linewidth=0.4)
ax1.axvline(df['sale_price'].median() / 1e3, color=PALETTE['danger'], lw=1.5, linestyle='--', label=f"Median: ${df['sale_price'].median()/1e3:.0f}K")
ax1.set_xlabel('Sale Price ($K)')
ax1.set_ylabel('Count')
ax1.set_title('Sale Price Distribution')
ax1.legend(fontsize=9)

# Price by neighborhood
ax2 = fig.add_subplot(gs[0, 2])
neigh_med = df.groupby('neighborhood')['sale_price'].median().sort_values(ascending=False)
colors_neigh = [PALETTE['primary'], PALETTE['success'], PALETTE['warning'], PALETTE['danger']]
ax2.barh(neigh_med.index, neigh_med.values / 1e3, color=colors_neigh, alpha=0.85)
ax2.set_xlabel('Median Price ($K)')
ax2.set_title('Price by Neighborhood')

# Sqft vs Price
ax3 = fig.add_subplot(gs[1, :2])
sc = ax3.scatter(df['sqft_living'], df['sale_price'] / 1e3, alpha=0.25, s=8,
                 c=df['overall_condition'], cmap='RdYlGn', vmin=1, vmax=5)
plt.colorbar(sc, ax=ax3, label='Condition', shrink=0.8)
ax3.set_xlabel('Living Area (sqft)')
ax3.set_ylabel('Sale Price ($K)')
ax3.set_title('Living Area vs Sale Price (color = condition)')

# Year built vs price
ax4 = fig.add_subplot(gs[1, 2])
decade = (df['year_built'] // 10) * 10
decade_med = df.groupby(decade)['sale_price'].median()
ax4.plot(decade_med.index, decade_med.values / 1e3, color=PALETTE['purple'], marker='o', markersize=4, linewidth=1.5)
ax4.set_xlabel('Decade Built')
ax4.set_ylabel('Median Price ($K)')
ax4.set_title('Price by Decade Built')
ax4.tick_params(axis='x', rotation=45)

# Bedrooms boxplot
ax5 = fig.add_subplot(gs[2, 0])
data_by_bed = [df[df['bedrooms'] == b]['sale_price'].values / 1e3 for b in sorted(df['bedrooms'].unique())]
bp = ax5.boxplot(data_by_bed, patch_artist=True, medianprops=dict(color='white', linewidth=1.5))
for patch, color in zip(bp['boxes'], [PALETTE['primary'], PALETTE['success'], PALETTE['warning'], PALETTE['danger']]):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax5.set_xticklabels(sorted(df['bedrooms'].unique()))
ax5.set_xlabel('Bedrooms')
ax5.set_ylabel('Sale Price ($K)')
ax5.set_title('Price by Bedrooms')

# Pool & Fireplace
ax6 = fig.add_subplot(gs[2, 1])
features_impact = {
    'Pool': df.groupby('has_pool')['sale_price'].median(),
    'Fireplace': df.groupby('has_fireplace')['sale_price'].median(),
}
x = np.arange(2)
w = 0.3
for i, (feat, vals) in enumerate(features_impact.items()):
    ax6.bar(x + i * w, vals.values / 1e3, width=w,
            color=[PALETTE['muted'], PALETTE['primary']][i], alpha=0.85, label=feat)
ax6.set_xticks(x + w / 2)
ax6.set_xticklabels(['No', 'Yes'])
ax6.set_ylabel('Median Price ($K)')
ax6.set_title('Pool & Fireplace Impact')
ax6.legend(fontsize=9)

# Garage
ax7 = fig.add_subplot(gs[2, 2])
gar_med = df.groupby('garage_cars')['sale_price'].median().dropna()
ax7.bar(gar_med.index.astype(str), gar_med.values / 1e3, color=PALETTE['success'], alpha=0.85)
ax7.set_xlabel('Garage Cars')
ax7.set_ylabel('Median Price ($K)')
ax7.set_title('Price by Garage Size')

plt.savefig(f'{PLOTS_DIR}/01_eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 01_eda_overview.png")


# ─────────────────────────────────────────
# 3. CORRELATION HEATMAP
# ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
num_df = df.select_dtypes(include='number').dropna()
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
            annot=True, fmt='.2f', linewidths=0.4, ax=ax,
            annot_kws={'size': 8}, square=True)
ax.set_title('Feature Correlation Heatmap', fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 02_correlation_heatmap.png")


# ─────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────
print("\n[3] Preprocessing...")

df_clean = df.copy()

# Impute missing values
num_cols_with_na = ['bathrooms', 'lot_area', 'garage_cars']
for col in num_cols_with_na:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
print(f"   Missing values after imputation: {df_clean.isnull().sum().sum()}")

# Feature engineering
df_clean['house_age']      = 2024 - df_clean['year_built']
df_clean['total_rooms']    = df_clean['bedrooms'] + df_clean['bathrooms']
df_clean['price_per_sqft'] = df_clean['sale_price'] / df_clean['sqft_living']  # will drop later
df_clean['is_new']         = (df_clean['house_age'] < 10).astype(int)
df_clean['large_house']    = (df_clean['sqft_living'] > 2500).astype(int)
df_clean['premium_neigh']  = df_clean['neighborhood'].isin(['B']).astype(int)
print("   Feature engineering complete. New features: house_age, total_rooms, is_new, large_house, premium_neigh")

# Encode categorical
le = LabelEncoder()
df_clean['neighborhood_enc'] = le.fit_transform(df_clean['neighborhood'])

# Define features
drop_cols = ['sale_price', 'year_built', 'neighborhood', 'price_per_sqft']
X = df_clean.drop(columns=drop_cols)
y = df_clean['sale_price']

print(f"   Features used ({len(X.columns)}): {list(X.columns)}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"   Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

# Scale
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ─────────────────────────────────────────
# 5. MODELING
# ─────────────────────────────────────────
print("\n[4] Training models...")

models = {
    'Linear Regression':   LinearRegression(),
    'Ridge Regression':    Ridge(alpha=10),
    'Lasso Regression':    Lasso(alpha=100),
    'Random Forest':       RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1),
    'Gradient Boosting':   GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42),
}

results = {}
for name, model in models.items():
    if 'Forest' in name or 'Boost' in name:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    else:
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'preds': preds, 'model': model}
    print(f"   {name:<25}  MAE=${mae:>8,.0f}  RMSE=${rmse:>8,.0f}  R²={r2:.4f}")

# Pick best model by R²
best_name = max(results, key=lambda k: results[k]['R2'])
best_model = results[best_name]['model']
best_preds = results[best_name]['preds']
print(f"\n   Best model: {best_name} (R² = {results[best_name]['R2']:.4f})")


# ─────────────────────────────────────────
# 6. HYPERPARAMETER TUNING (best model)
# ─────────────────────────────────────────
print("\n[5] Tuning best model...")
if 'Random Forest' in best_name:
    param_grid = {'n_estimators': [200, 300], 'max_depth': [10, 15], 'min_samples_leaf': [2, 4]}
    gs_model = RandomForestRegressor(random_state=42, n_jobs=-1)
elif 'Gradient' in best_name:
    param_grid = {'n_estimators': [200, 300], 'learning_rate': [0.05, 0.1], 'max_depth': [4, 6]}
    gs_model = GradientBoostingRegressor(random_state=42)
else:
    param_grid = {'alpha': [1, 10, 100]}
    gs_model = Ridge()

gs = GridSearchCV(gs_model, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=0)
gs.fit(X_train, y_train)
tuned_preds = gs.best_estimator_.predict(X_test)
tuned_r2    = r2_score(y_test, tuned_preds)
tuned_mae   = mean_absolute_error(y_test, tuned_preds)
tuned_rmse  = np.sqrt(mean_squared_error(y_test, tuned_preds))
print(f"   Best params: {gs.best_params_}")
print(f"   Tuned — MAE=${tuned_mae:,.0f}  RMSE=${tuned_rmse:,.0f}  R²={tuned_r2:.4f}")

final_model  = gs.best_estimator_
final_preds  = tuned_preds


# ─────────────────────────────────────────
# 7. MODEL COMPARISON PLOT
# ─────────────────────────────────────────
print("\n[6] Generating model comparison plot...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Model Comparison', fontsize=14, fontweight='bold', y=1.01)

model_names = list(results.keys())
short_names = ['Linear', 'Ridge', 'Lasso', 'Rand\nForest', 'Grad\nBoost']
metrics = ['MAE', 'RMSE', 'R2']
bar_colors = [PALETTE['primary'], PALETTE['success'], PALETTE['warning'], PALETTE['purple'], PALETTE['danger']]

for i, metric in enumerate(metrics):
    vals = [results[n][metric] for n in model_names]
    bars = axes[i].bar(short_names, vals, color=bar_colors, alpha=0.85, width=0.55)
    axes[i].set_title(metric)
    if metric == 'R2':
        axes[i].set_ylim(0, 1.05)
    for bar, val in zip(bars, vals):
        label = f'{val:.3f}' if metric == 'R2' else f'${val/1000:.1f}K'
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                     label, ha='center', va='bottom', fontsize=8, color=PALETTE['text'])

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/03_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 03_model_comparison.png")


# ─────────────────────────────────────────
# 8. PREDICTION PLOTS
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'Final Model Evaluation — {best_name}', fontsize=13, fontweight='bold')

# Actual vs Predicted
ax = axes[0]
lim_min = min(y_test.min(), final_preds.min()) / 1e3 * 0.95
lim_max = max(y_test.max(), final_preds.max()) / 1e3 * 1.05
ax.scatter(y_test / 1e3, final_preds / 1e3, alpha=0.3, s=10, color=PALETTE['primary'])
ax.plot([lim_min, lim_max], [lim_min, lim_max], '--', color=PALETTE['danger'], lw=1.5, label='Perfect prediction')
ax.set_xlabel('Actual Price ($K)')
ax.set_ylabel('Predicted Price ($K)')
ax.set_title('Actual vs Predicted')
ax.legend(fontsize=9)
ax.text(0.05, 0.95, f'R² = {tuned_r2:.4f}', transform=ax.transAxes,
        fontsize=10, va='top', color=PALETTE['success'], fontweight='bold')

# Residuals
residuals = (y_test - final_preds) / 1e3
ax2 = axes[1]
ax2.scatter(final_preds / 1e3, residuals, alpha=0.3, s=10, color=PALETTE['purple'])
ax2.axhline(0, color=PALETTE['danger'], linestyle='--', lw=1.5)
ax2.set_xlabel('Predicted Price ($K)')
ax2.set_ylabel('Residual ($K)')
ax2.set_title('Residual Plot')

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/04_prediction_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 04_prediction_evaluation.png")


# ─────────────────────────────────────────
# 9. FEATURE IMPORTANCE
# ─────────────────────────────────────────
if hasattr(final_model, 'feature_importances_'):
    fi = pd.Series(final_model.feature_importances_, index=X_train.columns).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [PALETTE['primary'] if v > fi.median() else PALETTE['muted'] for v in fi.values]
    ax.barh(fi.index, fi.values, color=colors, alpha=0.85)
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance', fontweight='bold')
    for i, (val, name) in enumerate(zip(fi.values, fi.index)):
        ax.text(val + 0.001, i, f'{val:.3f}', va='center', fontsize=8, color=PALETTE['text'])
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/05_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   Saved: 05_feature_importance.png")


# ─────────────────────────────────────────
# 10. SAVE MODEL & OBJECTS
# ─────────────────────────────────────────
print("\n[7] Saving model artifacts...")

with open(f'{MODELS_DIR}/final_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

with open(f'{MODELS_DIR}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

feature_info = {
    'feature_names': list(X_train.columns),
    'best_model_name': best_name,
    'metrics': {
        'MAE':  round(tuned_mae, 2),
        'RMSE': round(tuned_rmse, 2),
        'R2':   round(tuned_r2, 4),
    }
}
with open(f'{MODELS_DIR}/feature_info.pkl', 'wb') as f:
    pickle.dump(feature_info, f)

print(f"   Saved: final_model.pkl, scaler.pkl, feature_info.pkl")

print("\n" + "=" * 55)
print("  PIPELINE COMPLETE")
print(f"  Best Model : {best_name}")
print(f"  MAE        : ${tuned_mae:,.0f}")
print(f"  RMSE       : ${tuned_rmse:,.0f}")
print(f"  R² Score   : {tuned_r2:.4f}")
print("=" * 55)
