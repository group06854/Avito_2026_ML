"""Все настройки проекта в одном месте."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

GROUP_COL = "search_id"
ITEM_COL = "item_id"
TARGET_COL = "target"   # 0 - ничего, 1 - открытие, 3 - контакт
DAY_COL = "day"

# Делим по времени: модель проверяется на показах из будущего.
TRAIN_DAYS = (0, 1, 2)
VALID_DAYS = (3,)

K = 10

WORD_TFIDF = dict(ngram_range=(1, 2), max_features=200_000, min_df=2,
                  max_df=0.98, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
CHAR_TFIDF = dict(analyzer="char_wb", ngram_range=(3, 5), max_features=200_000,
                  min_df=5, sublinear_tf=True)
CHAR_SAMPLE_SIZE = 200_000   # char TF-IDF на всех текстах требует много памяти
BATCH_SIZE = 100_000

MODEL_PARAMS = dict(depth=8, learning_rate=0.05, random_seed=42)
MAX_ITERATIONS = 1500
EARLY_STOPPING_ROUNDS = 100
