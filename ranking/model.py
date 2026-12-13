"""Модель CatBoost Ranker и выбор устройства."""
import numpy as np
from catboost import CatBoostRanker, Pool
from catboost.utils import get_gpu_device_count

from ranking import config as c


def _gpu_works():
    """Пробное обучение: проверяет, что обе функции потерь запускаются на GPU."""
    try:
        if get_gpu_device_count() < 1:
            return False
        x = np.random.default_rng(0).random((200, 3))
        probe = Pool(x, [0, 1, 0, 3] * 50, group_id=np.repeat(np.arange(20), 10))
        for loss in ("YetiRank", "QuerySoftMax"):
            CatBoostRanker(iterations=1, loss_function=loss, task_type="GPU",
                           devices="0", verbose=False,
                           allow_writing_files=False).fit(probe)
        return True
    except Exception as error:
        print("GPU не запустился:", error)
        return False


def resolve_device(requested):
    """auto, gpu или cpu -> "GPU" или "CPU"."""
    if requested != "cpu" and _gpu_works():
        return "GPU"
    if requested == "gpu":
        raise SystemExit("GPU недоступен. Запустите с --device cpu")
    return "CPU"


def make_pool(df, features, cat_features, with_label=True):
    return Pool(df[features], df[c.TARGET_COL] if with_label else None,
                group_id=df[c.GROUP_COL], cat_features=cat_features)


def make_model(loss, iterations, device):
    params = dict(c.MODEL_PARAMS, task_type=device)
    if device == "GPU":
        params["devices"] = "0"
    return CatBoostRanker(
        **params, iterations=iterations, loss_function=loss,
        eval_metric=f"NDCG:top={c.K};type=Base",
        verbose=100, allow_writing_files=False)
