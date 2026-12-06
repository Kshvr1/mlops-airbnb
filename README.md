# Airbnb MLOps · Курсовой проект

Сквозной ML-пайплайн для предсказания стоимости аренды жилья **Inside Airbnb** (регрессия `price`).

## Структура репозитория

* `01_read_data.ipynb` — чтение датасета из Yandex Object Storage (S3) с резервным переходом на локальный файл `data/train.csv`.
* `02_train_pipeline.ipynb` — разведка, сравнение моделей (`DummyRegressor`, `Ridge`, `RandomForestRegressor`), сборка `sklearn Pipeline` и сериализация в `artifacts/model.pkl`.
* `src/train.py` — скрипт пакетного обучения модели для Docker Batch.
* `src/api.py` — REST API сервис на FastAPI для получения прогнозов (`POST /predict`).
* `Dockerfile.train` и `Dockerfile.api` — образы для обучения и инференса.
* `compose.yaml` — оркестрация контейнеров `train` и `api` с общим volume для артефактов модели.
* `requirements.txt` — список Python-зависимостей.
* `.env.example` — шаблон переменных окружения без секретных ключей.

## Настройка переменных окружения

Скопируйте `.env.example` в `.env` и заполните ключи доступа к S3:

```bash
cp .env.example .env
```

Переменные в `.env`:
* `AWS_ACCESS_KEY_ID` — идентификатор ключа S3;
* `AWS_SECRET_ACCESS_KEY` — секретный ключ S3;
* `S3_ENDPOINT_URL` — `https://yandexcloud.net`;
* `S3_BUCKET` — имя бакета (`mlops26-course-bucket`);
* `S3_KEY` — путь к объекту (`prepared/train.csv`).

## Запуск через Docker Compose

Сборка и запуск полного пайплайна (сначала отработает контейнер `train` и сохранит `model.pkl`, затем запустится `api` на порту `8000`):

```bash
docker compose up --build
```

## Пример запроса к API

Проверка работоспособности сервиса:

```bash
curl http://localhost:8000/health
```

Получение прогноза цены аренды:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 52.37,
    "longitude": 4.89,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Centrum-West",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```
