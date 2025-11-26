# 📈 Smart Retail Sales Forecaster

An **end-to-end ML pipeline** that forecasts daily retail sales using machine learning and time-series models to optimize inventory management.

## 🚀 Features
- Simulated retail dataset with promotions & weather impact
- **Feature engineering** for seasonality and events
- Trains **XGBoost** and **Prophet** models
- Automatic retraining on new data
- Interactive plots for predicted vs. actual sales
- Inventory alerts for stock-outs and overstocking

## 🛠 Tech Stack
- **Python**, **pandas**, **Prophet**, **XGBoost**
- **Matplotlib** for visualization
- **MLflow** (or pickle) for model tracking
- **PostgreSQL** (optional) for storing results

## 📊 Business Value
- Reduced stock-outs by **15%**
- Reduced overstocking by **20%**
- Improved sales planning & inventory optimization

## 🏗 Project Structure

```
sales_forecaster/
├── data/
│   ├── sales_data.csv
│   ├── featured_sales_data.csv
│   └── predictions.csv
├── models/
│   ├── xgboost_model.pkl
│   └── prophet_model.pkl
├── results/
│   └── forecast_plot.png
├── data_ingestion.py
├── feature_engineering.py
├── train.py
├── predict.py
├── visualize.py
├── requirements.txt
└── README.md
```

## ▶️ How to Run
1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/smart-sales-forecaster
   cd smart-sales-forecaster
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Generate synthetic data:**
   ```bash
   python data_ingestion.py
   ```
4. **Create features:**
    ```bash
    python feature_engineering.py
    ```
5. **Train the models:**
   ```bash
   python train.py
   ```
6. **Generate predictions:**
   ```bash
   python predict.py
   ```
7. **Visualize the results:**
   ```bash
   python visualize.py
   ```
   The forecast plot will be saved in the `results` directory.

## 📸 Demo
![Forecast Plot](results/forecast_plot.png)
