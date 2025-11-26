
import pandas as pd
import numpy as np

def generate_sales_data(num_rows=1000):
    """
    Generates a synthetic sales dataset.

    Args:
        num_rows (int): The number of rows to generate.

    Returns:
        pd.DataFrame: A DataFrame with synthetic sales data.
    """
    # Set a seed for reproducibility
    np.random.seed(42)

    # Generate date range
    dates = pd.to_datetime(pd.date_range(start='2022-01-01', periods=num_rows, freq='D'))

    # Generate store and product IDs
    store_ids = np.random.randint(1, 11, size=num_rows)
    product_ids = np.random.randint(100, 121, size=num_rows)

    # Generate sales data with seasonality and trend
    base_sales = np.linspace(50, 150, num=num_rows)
    seasonal_component = 20 * np.sin(np.arange(num_rows) * 2 * np.pi / 365)
    noise = np.random.normal(0, 10, size=num_rows)
    sales = base_sales + seasonal_component + noise
    sales = np.maximum(sales, 10)  # Ensure sales are positive

    # Generate promotions and weather data
    promotions = np.random.choice([0, 1], size=num_rows, p=[0.8, 0.2])
    weather = np.random.choice(['Sunny', 'Rainy', 'Cloudy'], size=num_rows, p=[0.6, 0.2, 0.2])

    # Create DataFrame
    data = pd.DataFrame({
        'date': dates,
        'store_id': store_ids,
        'product_id': product_ids,
        'sales': sales,
        'promotions': promotions,
        'weather': weather
    })

    return data

if __name__ == "__main__":
    # Generate and save the data
    sales_data = generate_sales_data()
    sales_data.to_csv('data/sales_data.csv', index=False)
    print("Synthetic sales data generated and saved to data/sales_data.csv")
