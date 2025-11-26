import pandas as pd

def create_features(df):
    """
    Creates time-series features from a DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame with a 'date' column.

    Returns:
        pd.DataFrame: The DataFrame with added features.
    """
    df['date'] = pd.to_datetime(df['date'])
    df['dayofweek'] = df['date'].dt.dayofweek
    df['quarter'] = df['date'].dt.quarter
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['dayofyear'] = df['date'].dt.dayofyear
    df['dayofmonth'] = df['date'].dt.day
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)

    # Moving averages
    df['sales_moving_avg_7'] = df['sales'].rolling(window=7).mean().fillna(0)
    df['sales_moving_avg_30'] = df['sales'].rolling(window=30).mean().fillna(0)

    # Holiday flags (example: New Year's Day)
    df['is_holiday'] = (df['date'].dt.month == 1) & (df['date'].dt.day == 1)

    # Promotion indicators
    df['is_promo'] = df['promotions'].astype(int)

    # Weather features (one-hot encoding)
    df = pd.get_dummies(df, columns=['weather'], prefix='weather')

    return df

if __name__ == '__main__':
    # Load the data
    sales_data = pd.read_csv('data/sales_data.csv')

    # Create features
    featured_data = create_features(sales_data)

    # Save the featured data
    featured_data.to_csv('data/featured_sales_data.csv', index=False)
    print("Feature engineering complete. Data saved to data/featured_sales_data.csv")