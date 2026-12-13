"""Загрузка данных и разбиение по дням."""
import pandas as pd

from ranking import config as c

SOURCE_COLUMNS = [
    c.GROUP_COL, c.ITEM_COL, c.DAY_COL, "query", "title",
    "pctr", "price", "item_age_days", "category", "location_id",
]


def read(name, required=()):
    """Читает data/<name>.csv или .csv.gz и проверяет наличие колонок."""
    for path in (c.DATA_DIR / f"{name}.csv", c.DATA_DIR / f"{name}.csv.gz"):
        if path.exists():
            print("Читаю", path.name)
            df = pd.read_csv(path)
            missing = [col for col in required if col not in df.columns]
            if missing:
                raise ValueError(f"В {path.name} нет колонок: {missing}")
            return df
    raise FileNotFoundError(f"Нет файла {c.DATA_DIR / name}.csv (или .csv.gz)")


def read_train():
    return read("train", SOURCE_COLUMNS + [c.TARGET_COL])


def read_test():
    return read("test", SOURCE_COLUMNS)


def split_by_day(df):
    return (df[df[c.DAY_COL].isin(c.TRAIN_DAYS)],
            df[df[c.DAY_COL].isin(c.VALID_DAYS)])
