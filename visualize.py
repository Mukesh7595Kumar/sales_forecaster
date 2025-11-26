
import pandas as pd
import matplotlib.pyplot as plt

def plot_predictions(df):
    """
    Plots the actual vs. predicted sales.

    Args:
        df (pd.DataFrame): DataFrame with actual sales and predictions.
    """
    plt.figure(figsize=(15, 7))
    plt.plot(df['date'], df['sales'], label='Actual Sales')
    plt.plot(df['date'], df['xgboost_pred'], label='XGBoost Prediction')
    plt.plot(df['date'], df['prophet_pred'], label='Prophet Prediction')
    plt.title('Sales Forecast vs. Actuals')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/forecast_plot.png')
    plt.show()

if __name__ == '__main__':
    # Load predictions
    df = pd.read_csv('data/predictions.csv')
    df['date'] = pd.to_datetime(df['date'])

    # Create results directory
    import os
    if not os.path.exists('results'):
        os.makedirs('results')

    # Plot predictions
    plot_predictions(df)
    print("Forecast plot saved to results/forecast_plot.png")
