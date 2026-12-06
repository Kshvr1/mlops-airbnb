# Airbnb MLOps

Курсовой проект ML/DLOps.  
Данные: Inside Airbnb.  
Задача семинара: чтение CSV из S3 с резервным переходом на локальную копию (`data/train.csv`).

## Окружение и установка зависимостей

Создание и активация окружения `mlops26` (или установка через `pip install boto3 pandas`):

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 -y
```

## Запуск ноутбука

Регистрация ядра и запуск JupyterLab:

```bash
python -m ipykernel install --user --name mlops26
jupyter lab
```

В открывшемся ноутбуке `01_read_data.ipynb` выберите ядро **Python (mlops26)**.

## Источник данных

* **Датасет:** Inside Airbnb (подготовленный снимок `prepared/train.csv` в Yandex Object Storage S3).
* **Локальная резервная копия:** `data/train.csv` (исключена из Git).
