"""Сравнить варианты модели (обучение: дни 0-2, оценка: день 3).

python run_experiments.py --check   # быстрая проверка, по 1 итерации
python run_experiments.py           # полный запуск
"""
import argparse

from ranking import experiments
from ranking.model import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print("Устройство для CatBoost:", device)
    experiments.run(device, args.check)
    if args.check:
        print("\nПРОВЕРКА ПРОЙДЕНА: все варианты обучились и сохранились")


if __name__ == "__main__":
    main()
