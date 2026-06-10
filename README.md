# 🏠 House Price Prediction

A complete end-to-end machine learning project that predicts residential house prices using regression models, feature engineering, and a Streamlit web application.

---

## 📊 Results

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | $15,973 | $19,594 | **0.9164** |
| Ridge Regression | $16,007 | $19,620 | 0.9162 |
| Lasso Regression | $15,996 | $19,613 | 0.9163 |
| Random Forest | $19,124 | $23,857 | 0.8761 |
| Gradient Boosting | $15,851 | $19,692 | 0.9156 |

**Best model:** Linear Regression — R² = 0.9164 after tuning

---

## 🗂️ Project Structure

```
house_price_prediction/
│
├── data/
│   ├── house_data.csv                          # Dataset (1,500 records)
│   └── generate_data.py                        # Script to regenerate data
│
├── models/
│   ├── final_model.pkl                         # Trained model
│   ├── scaler.pkl                              # Feature scaler
│   └── feature_info.pkl                        # Feature names + metrics
│
├── plots/
│   ├── 01_eda_overview.png                     # EDA dashboard
│   ├── 02_correlation_heatmap.png              # Feature correlations
│   ├── 03_model_comparison.png                 # Model comparison bar charts
│   ├── 04_prediction_evaluation.png            # Actual vs Predicted + Residuals
│   └── 05_feature_importance.png               # Feature importance chart
│
├── notebooks/
│   └── House_Price_Prediction.ipynb            # Jupyter notebook (full walkthrough)
│
├── pipeline.py                                 # Full ML pipeline script
├── app.py                                      # Streamlit web application
├── requirements.txt                            # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the ML pipeline (trains models, saves plots)
```bash
python pipeline.py
```

### 4. Launch the web app
```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 🔍 Features Used

| Feature | Description |
|---|---|
| `sqft_living` | Total living area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `garage_cars` | Garage capacity (number of cars) |
| `lot_area` | Total lot area in square feet |
| `overall_condition` | House condition rating (1–5) |
| `has_pool` | Pool present (binary) |
| `has_fireplace` | Fireplace present (binary) |
| `house_age` | Age of the house (engineered) |
| `total_rooms` | Bedrooms + Bathrooms (engineered) |
| `is_new` | Built within last 10 years (engineered) |
| `large_house` | Living area > 2,500 sqft (engineered) |
| `premium_neigh` | Located in premium neighborhood (engineered) |
| `neighborhood_enc` | Encoded neighborhood category |

---

## 📈 Visualizations

**EDA Overview**
![EDA](plots/01_eda_overview.png)

**Correlation Heatmap**
![Heatmap](plots/02_correlation_heatmap.png)

**Model Comparison**
![Models](plots/03_model_comparison.png)

**Actual vs Predicted**
![Evaluation](plots/04_prediction_evaluation.png)

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas** — data manipulation
- **scikit-learn** — ML models, preprocessing, evaluation
- **matplotlib / seaborn** — visualizations
- **Streamlit** — web application
- **pickle** — model serialization

---

## 📦 Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account → select the repo → set `app.py` as the main file
4. Click **Deploy** — your app is live in minutes!

---

## 💡 Key Learnings

- Imputing missing values with median prevents data loss
- Feature engineering (house age, total rooms) can improve model performance
- Linear models perform surprisingly well on structured tabular data
- StandardScaler is essential for linear models but not tree-based ones
- GridSearchCV systematically finds the best hyperparameters

---

## 📬 Contact

Built by **Darshil Vaja** — [LinkedIn](https://linkedin.com/in/darshil-vaja) | [GitHub](https://github.com/darshhhhhh)
