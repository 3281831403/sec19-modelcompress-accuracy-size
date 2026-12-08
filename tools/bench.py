"""Benchmark harness for sec19-modelcompress-accuracy-size.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cmpsmall as mod

QUALITY_MIN = 0.88
SIZE_MAX = 48

import math
import random

DIM = 8
CLASSES = 4


def make_workload(seed, rows=520, queries=140, spread=0.30, profile="base"):
    rnd = random.Random(seed)
    centroids = [[rnd.uniform(-1.0, 1.0) for _ in range(DIM)] for _ in range(CLASSES)]
    if profile == "close":
        for label in range(1, CLASSES):
            for index in range(DIM):
                centroids[label][index] = centroids[0][index] + 0.7 * label * (1.0 if index % 2 == 0 else -1.0)
    elif profile == "noisy":
        spread = spread + 0.04
    elif profile == "pair":
        centroids = [[1.3 if label == 0 else -1.3 for _ in range(DIM)] for label in range(CLASSES)]

    def draw(label):
        return [centroids[label][index] + rnd.gauss(0.0, spread) for index in range(DIM)]

    samples = []
    for index in range(rows):
        label = index % 2 if profile == "pair" else index % CLASSES
        samples.append((draw(label), label))
    rnd.shuffle(samples)
    asks = []
    truth = []
    for _ in range(queries):
        label = rnd.randrange(2) if profile == "pair" else rnd.randrange(CLASSES)
        asks.append(draw(label))
        truth.append(label)
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    hits = 0
    for pred, want in zip(preds, truth):
        try:
            value = int(pred)
        except (TypeError, ValueError):
            continue
        if value == int(want):
            hits += 1
    return hits / len(truth)


PRED_KIND = "label"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


SCENARIOS = {
    "small": {'rows': 400, 'queries': 120, 'profile': 'pair'},
    "large": {'rows': 620, 'queries': 150},
}


def run(scale):
    workload = make_workload(41905, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
