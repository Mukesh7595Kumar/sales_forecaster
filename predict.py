
import pandas as pd
import pickle
import xgboost as xgb
from prophet.serialize import model_to_json, model_from_json


def load_models():
    """
    Loads the trained XGBoost and Prophet models.

    Returns:
        tuple: A tuple containing the loaded XGBoost and Prophet models.
    """
    with open('models/xgboost_model.pkl', 'rb') as f:
        xgboost_model = pickle.load(f)
    with open('models/prophet_model.pkl', 'rb') as f:
        prophet_model = pickle.load(f)
    return xgboost_model, prophet_model

def generate_predictions(xgboost_model, prophet_model, data):
    """
    Generates predictions using the trained models.

    Args:
        xgboost_model: The trained XGBoost model.
        prophet_model: The trained Prophet model.
        data (pd.DataFrame): The data to generate predictions for.

    Returns:
        pd.DataFrame: A DataFrame with the predictions.
    """
    # XGBoost predictions
    features = [col for col in data.columns if col not in ['date', 'sales']]
    dtest = xgb.DMatrix(data[features])
    data['xgboost_pred'] = xgboost_model.predict(dtest)

    # Prophet predictions
    prophet_data = data[['date']].rename(columns={'date': 'ds'})
    prophet_forecast = prophet_model.predict(prophet_data)
    data['prophet_pred'] = prophet_forecast['yhat'].values

    return data

if __name__ == '__main__':
    # Load models
    xgboost_model, prophet_model = load_models()

    # Load data
    df = pd.read_csv('data/featured_sales_data.csv')

    # Generate predictions
    predictions_df = generate_predictions(xgboost_model, prophet_model, df)

    # Save predictions
    predictions_df.to_csv('data/predictions.csv', index=False)
    print("Predictions generated and saved to data/predictions.csv")
