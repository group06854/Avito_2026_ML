
"""Обучить вариант на всех размеченных днях и записать submission.csv.

python make_submission.py base
Сначала нужен python run_experiments.py: оттуда берётся число деревьев.
"""

import argparse

import numpy as np

from ranking import config as c
from ranking import features as f
from ranking.data import read_test, read_train
from ranking.experiments import VARIANTS, output_dir
from ranking.model import make_model, make_pool, resolve_device
from ranking.text_features import fit_vectorizers


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("variant", choices=list(VARIANTS))
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    out = output_dir(device)
    done = out / f"{args.variant}.npz"

    if not done.exists():
        raise SystemExit(
            f"Нет {done}. Сначала run_experiments.py на том же устройстве"
        )

    extra, cats, loss = VARIANTS[args.variant]

    with np.load(done) as saved:
        trees = int(saved["trees"])

    keys = [c.GROUP_COL, c.ITEM_COL]

    train, test = read_train(), read_test()

    word, char = fit_vectorizers(train)

    train = f.build(train, word, char)
    test = f.build(test, word, char)

    cols = f.BASE + extra

    model = make_model(loss, trees, device)
    model.fit(make_pool(train, cols, cats))
    model.save_model(str(out / f"final_{args.variant}.cbm"))

    test["score"] = model.predict(
        make_pool(test, cols, cats, with_label=False)
    )

    result = test[keys + ["score"]].copy()

    if result.duplicated(keys).any() or not np.isfinite(result["score"]).all():
        raise SystemExit(
            "В ответе есть дубли пар или некорректные скоры"
        )

    result.to_csv(c.ROOT / "submission.csv", index=False)

    print(f"Готово: submission.csv, {len(result):,} строк")


if __name__ == "__main__":
    main()
