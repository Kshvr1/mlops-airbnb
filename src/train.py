import os
import pickle
from pathlib import Path
from typing import Tuple

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights"
]
CATEGORY_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]

def load_data() -> pd.DataFrame:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/train.csv")
    local_path = Path(os.getenv("LOCAL_DATA_PATH", "data/train.csv"))

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://yandexcloud.net"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION", "ru-central1"),
    )

    try:
        print(f"Загружаем данные из S3: s3://{bucket}/{key}")
        response = s3.get_object(Bucket=bucket, Key=key)
        return pd.read_csv(response["Body"])
    except (BotoCoreError, ClientError, OSError) as e:
        print(f"Ошибка S3 ({type(e).__name__}): переходим к локальному файлу {local_path}")
        return pd.read_csv(local_path)

def prepare_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    if not pd.api.types.is_numeric_dtype(df["price"]):
        df["price"] = (
            df["price"].astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )
    df = df.dropna(subset=["price"]).copy()

    X = df[NUMERIC_COLUMNS + CATEGORY_COLUMNS].copy()
    y = df["price"].copy()
    return X, y


def build_pipeline(model_type: str = "ridge", **model_params) -> Pipeline:
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC_COLUMNS),
        ("category", categorical_pipeline, CATEGORY_COLUMNS)
    ], remainder="drop")

    if model_type == "ridge":
        estimator = Ridge(**model_params)
    elif model_type == "random_forest":
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1, **model_params)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")

    return Pipeline([
        ("prepare", preprocessor),
        ("model", estimator)
    ])

def main():
    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline(model_type="ridge", alpha=1.0)

    print("Обучаем модель Ridge...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print(f"Test MAE: {mean_absolute_error(y_test, preds):.2f}")
    print(f"Test RMSE: {mean_squared_error(y_test, preds) ** 0.5:.2f}")

    model_path = Path(os.getenv("MODEL_PATH", "/app/artifacts/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as f:
        pickle.dump(pipeline, f)

    print(f"Модель успешно сохранена в {model_path}")

if __name__ == "__main__":
    main()
