import numpy as np
import pandas as pd

np.random.seed(42)
n = 1500

sqft = np.random.normal(1800, 600, n).clip(500, 5000)
bedrooms = np.random.choice([2, 3, 4, 5], n, p=[0.15, 0.45, 0.30, 0.10])
bathrooms = np.random.choice([1, 1.5, 2, 2.5, 3], n, p=[0.10, 0.15, 0.35, 0.25, 0.15])
garage = np.random.choice([0, 1, 2, 3], n, p=[0.10, 0.25, 0.45, 0.20])
year_built = np.random.randint(1950, 2023, n)
lot_area = np.random.normal(8500, 3000, n).clip(2000, 25000)
neighborhood = np.random.choice(['A', 'B', 'C', 'D'], n, p=[0.25, 0.30, 0.25, 0.20])
condition = np.random.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.10, 0.40, 0.30, 0.15])
has_pool = np.random.choice([0, 1], n, p=[0.80, 0.20])
has_fireplace = np.random.choice([0, 1], n, p=[0.55, 0.45])

neigh_map = {'A': 1.0, 'B': 1.15, 'C': 0.85, 'D': 0.70}
neigh_factor = np.array([neigh_map[x] for x in neighborhood])

price = (
    50 * sqft
    + 15000 * bedrooms
    + 18000 * bathrooms
    + 12000 * garage
    + 200 * (year_built - 1950)
    + 3 * lot_area
    + 20000 * condition
    + 15000 * has_pool
    + 8000 * has_fireplace
) * neigh_factor

noise = np.random.normal(0, 15000, n)
price = (price + noise).clip(50000, 1200000)

df = pd.DataFrame({
    'sqft_living': sqft.astype(int),
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'garage_cars': garage,
    'year_built': year_built,
    'lot_area': lot_area.astype(int),
    'neighborhood': neighborhood,
    'overall_condition': condition,
    'has_pool': has_pool,
    'has_fireplace': has_fireplace,
    'sale_price': price.astype(int)
})

# Introduce ~8% missing values in a few columns for realism
for col in ['bathrooms', 'lot_area', 'garage_cars']:
    mask = np.random.random(n) < 0.08
    df.loc[mask, col] = np.nan

df.to_csv('/home/claude/house_price_prediction/data/house_data.csv', index=False)
print(f"Dataset saved: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())
