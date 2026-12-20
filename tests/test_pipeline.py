import io
import pickle
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.train import build_pipeline, load_data, prepare_data


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame({
        "latitude": [52.37, 52.38, 52.36, 52.35, 52.39, 52.34],
        "longitude": [4.89, 4.90, 4.88, 4.87, 4.91, 4.86],
        "accommodates": list((2, 4, 2, 6, 3, 2)),
        "bathrooms": [1.0, 2.0, 1.0, 2.5, 1.5, 1.0],
        "bedrooms": [1.0, 2.0, 1.0, 3.0, 2.0, 1.0],
        "beds": [1.0, 2.0, 1.0, 4.0, 2.0, 1.0],
        "minimum_nights": list((2, 3, 1, 5, 2, 1)),
        "neighbourhood_cleansed": [
            "Centrum-West", "De Baarsjes", "Centrum-Oost",
            "Zuid", "Noord", "Oud-West"
        ],
        "property_type": [
            "Entire rental unit", "Entire home", "Private room",
            "Entire condo", "Entire loft", "Entire rental unit"
        ],
        "room_type": [
            "Entire home/apt", "Entire home/apt", "Private room",
            "Entire home/apt", "Entire home/apt", "Entire home/apt"
        ],
        "price": ["$150.00", "$220.00", "$95.00", "$310.00", "$180.00", "$130.00"],
    })


def test_load_and_prepare_data(monkeypatch, sample_raw_df):
    csv_bytes = sample_raw_df.to_csv(index=False).encode("utf-8")
    mock_s3 = MagicMock()
    mock_s3.get_object.return_value = {"Body": io.BytesIO(csv_bytes)}
    monkeypatch.setattr("src.train.boto3.client", lambda *args, **kwargs: mock_s3)

    loaded_df = load_data()
    assert len(loaded_df) == len(sample_raw_df)

    X, y = prepare_data(loaded_df)
    assert X.shape == (6, 10)
    assert len(y) == 6
    assert pd.api.types.is_numeric_dtype(y)
    assert float(y.iloc[0]) == 150.0


def test_pipeline_transform_and_predictions(sample_raw_df):
    X, y = prepare_data(sample_raw_df)
    pipeline = build_pipeline(model_type="ridge", alpha=1.0)
    pipeline.fit(X, y)

    transformed = pipeline.named_steps["prepare"].transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()

    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert np.isfinite(preds).all()


def test_pipeline_save_and_load(tmp_path, sample_raw_df):
    X, y = prepare_data(sample_raw_df)
    pipeline = build_pipeline(model_type="ridge", alpha=1.0)
    pipeline.fit(X, y)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as f:
        pickle.dump(pipeline, f)

    with model_file.open("rb") as f:
        loaded_pipeline = pickle.load(f)

    orig_preds = pipeline.predict(X)
    loaded_preds = loaded_pipeline.predict(X)
    assert np.allclose(orig_preds, loaded_preds)


def test_api_predict_endpoint(tmp_path, monkeypatch, sample_raw_df):
    X, y = prepare_data(sample_raw_df)
    pipeline = build_pipeline(model_type="ridge", alpha=1.0)
    pipeline.fit(X, y)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as f:
        pickle.dump(pipeline, f)

    monkeypatch.setattr(api_module, "MODEL_PATH", model_file)

    payload = {
        "latitude": 52.37,
        "longitude": 4.89,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Centrum-West",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }

    with TestClient(api_module.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
