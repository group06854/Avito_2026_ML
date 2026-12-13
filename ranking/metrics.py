"""NDCG@10 по правилам задачи."""
import numpy as np
import pandas as pd

from ranking import config as c


def group_ndcg(df, scores):
    """Возвращает NDCG@10 каждой выдачи, где есть хотя бы один target > 0.

    Вклад позиции i равен target / log2(i + 1). Строки df должны быть
    отсортированы по item_id внутри выдачи: устойчивая сортировка по score
    тогда сама разрешает равенство в пользу меньшего item_id.
    """
    data = pd.DataFrame({"g": df[c.GROUP_COL].to_numpy(),
                         "y": df[c.TARGET_COL].to_numpy(float),
                         "s": scores})

    def dcg(order_by):
        ranked = data.sort_values(["g", order_by], ascending=[True, False],
                                  kind="mergesort")
        pos = ranked.groupby("g").cumcount().to_numpy()
        gain = np.where(pos < c.K, ranked["y"].to_numpy() / np.log2(pos + 2), 0)
        return pd.Series(gain, index=ranked["g"]).groupby(level=0).sum()

    actual, ideal = dcg("s"), dcg("y")
    return (actual[ideal > 0] / ideal[ideal > 0]).to_numpy()
