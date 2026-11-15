"""Prediction function as a command: input CSV (record schema) -> output CSV (prediction goal).

Usage:
    .venv/bin/python predict.py input.csv prediction.csv
"""

import sys
import time

import pandas as pd

from model.predictor import Predictor


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: predict.py <input.csv> <output.csv>")
    started = time.time()
    data = pd.read_csv(sys.argv[1], sep=",", decimal=".")
    prediction = Predictor().predict(data)
    prediction.to_csv(sys.argv[2], sep=",", decimal=".", header=True, index=False)
    print(prediction.to_string(index=False))
    print(f"Done in {time.time() - started:.2f}s -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
