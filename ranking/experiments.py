"""Сравнение вариантов: каждый добавляет к базовому один блок признаков."""
import os
import shutil

import numpy as np
import pandas as pd

from ranking import config as c
from ranking import features as f
from ranking.data import read_train, split_by_day
from ranking.metrics import group_ndcg
from ranking.model import make_model, make_pool
from ranking.text_features import fit_vectorizers

# имя: (добавленные признаки, категориальные, функция потерь)
# Первым должен идти base: с ним сравниваются остальные.
VARIANTS = {
    "base": ([], [], "YetiRank"),
    "cat_category": ([], ["category"], "YetiRank"),
    "pctr_context": (f.PCTR_CONTEXT, [], "YetiRank"),
    "text_context": (f.TEXT_CONTEXT, [], "YetiRank"),
    "lemmas": (f.LEMMA, [], "YetiRank"),
    "char_tfidf": (f.CHAR, [], "YetiRank"),
    "querysoftmax": ([], [], "QuerySoftMax"),
    "all_features": (f.PCTR_CONTEXT + f.TEXT_CONTEXT + f.LEMMA + f.CHAR, [], "YetiRank"),
}


def output_dir(device, check=False):
    """CPU, GPU и проверочные запуски лежат раздельно."""
    kind = "check" if check else "experiments"
    return c.ARTIFACTS_DIR / f"{kind}_{device.lower()}"


def _save_result(path, **data):
    # сначала временный файл, чтобы после сбоя не остался недописанный
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as file:
        np.savez(file, **data)
    os.replace(tmp, path)


def run(device, check=False):
    """Обучает все варианты. check=True: 200 выдач на день и 1 итерация."""
    out = output_dir(device, check)
    if check:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    df = read_train()
    if check:
        ids = (df[[c.GROUP_COL, c.DAY_COL]].drop_duplicates()
               .groupby(c.DAY_COL).head(200)[c.GROUP_COL])
        df = df[df[c.GROUP_COL].isin(ids)]
    train, valid = split_by_day(df)
    del df
    print("Обучаю TF-IDF...")
    word, char = fit_vectorizers(train)
    train, valid = f.build(train, word, char), f.build(valid, word, char)

    results, baseline = [], None
    for name, (extra, cats, loss) in VARIANTS.items():
        print(f"\n=== {name}")
        done = out / f"{name}.npz"
        if done.exists():
            print("Уже посчитано, пропускаю")
            with np.load(done) as saved:
                scores, trees = saved["scores"], int(saved["trees"])
        else:
            cols = f.BASE + extra
            train_pool = make_pool(train, cols, cats)
            valid_pool = make_pool(valid, cols, cats)
            model = make_model(loss, 1 if check else c.MAX_ITERATIONS, device)
            model.fit(train_pool, eval_set=valid_pool,
                      early_stopping_rounds=c.EARLY_STOPPING_ROUNDS,
                      use_best_model=True)
            model.save_model(str(out / f"{name}.cbm"))
            scores = group_ndcg(valid, model.predict(valid_pool))
            trees = model.tree_count_
            _save_result(done, scores=scores, trees=trees)

        baseline = scores if baseline is None else baseline
        delta = scores - baseline  # парная разница по тем же выдачам
        results.append({"variant": name, "ndcg@10": scores.mean(),
                        "delta": delta.mean(),
                        "std_err": delta.std(ddof=1) / np.sqrt(len(delta)),
                        "trees": trees})
        table = pd.DataFrame(results)
        print(table.to_string(index=False))
        try:
            table.to_csv(out / "experiments.csv", index=False)
        except PermissionError:
            print("Закройте experiments.csv, запишу на следующем шаге")
