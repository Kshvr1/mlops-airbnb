import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data() -> pd.DataFrame:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/train.csv")
    local_path = Path(os.getenv("LOCAL_DATA_PATH", "/app/data/train.csv"))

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


def main():
    df = load_data()

    if df["price"].dtype == "object":
        df["price"] = (
            df["price"].str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )
    df = df.dropna(subset=["price"]).copy()

    numeric_columns = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights"
    ]
    category_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    X = df[numeric_columns + category_columns].copy()
    y = df["price"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, category_columns)
    ], remainder="drop")

    pipeline = Pipeline([
        ("prepare", preprocessor),
        ("model", Ridge(alpha=1.0))
    ])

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
