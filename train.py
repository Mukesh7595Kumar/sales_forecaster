
import pandas as pd
import xgboost as xgb
from prophet import Prophet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import mlflow
import mlflow.xgboost
import mlflow.prophet
import pickle

def train_xgboost_model(X_train, y_train):
    """
    Trains an XGBoost model.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.

    Returns:
        xgb.Booster: The trained XGBoost model.
    """
    with mlflow.start_run(run_name="XGBoost Training") as run:
        dtrain = xgb.DMatrix(X_train, label=y_train)
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'eta': 0.1,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8
        }
        model = xgb.train(params, dtrain, num_boost_round=100)
        mlflow.xgboost.log_model(model, "xgboost-model")
        mlflow.log_params(params)
        return model

def train_prophet_model(train_data):
    """
    Trains a Prophet model.

    Args:
        train_data (pd.DataFrame): Training data with 'ds' and 'y' columns.

    Returns:
        Prophet: The trained Prophet model.
    """
    with mlflow.start_run(run_name="Prophet Training") as run:
        model = Prophet()
        model.fit(train_data)
        mlflow.prophet.log_model(model, "prophet-model")
        return model

if __name__ == '__main__':
    # Load data
    df = pd.read_csv('data/featured_sales_data.csv')
    df['date'] = pd.to_datetime(df['date'])

    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, shuffle=False)

    # XGBoost training
    features = [col for col in df.columns if col not in ['date', 'sales']]
    X_train, y_train = train_df[features], train_df['sales']
    xgboost_model = train_xgboost_model(X_train, y_train)

    # Prophet training
    prophet_train_df = train_df[['date', 'sales']].rename(columns={'date': 'ds', 'sales': 'y'})
    prophet_model = train_prophet_model(prophet_train_df)

    # Save models using pickle
    with open('models/xgboost_model.pkl', 'wb') as f:
        pickle.dump(xgboost_model, f)
    with open('models/prophet_model.pkl', 'wb') as f:
        pickle.dump(prophet_model, f)

    print("Models trained and saved to 'models/' directory.")
