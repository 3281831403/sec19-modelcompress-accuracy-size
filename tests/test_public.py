"""Public acceptance tests for sec19-modelcompress-accuracy-size.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_classifier_baseline():
    assert_balanced(1941, rows=520, queries=140)


def test_close_centroids():
    assert_balanced(1943, rows=600, queries=150, profile='close')


def test_shuffled_training_order():
    assert_balanced(1946, rows=560, queries=140, profile='close')


def test_roundtrip_prototypes():
    workload = make_workload(1944, rows=480, queries=130)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_noisy_features():
    assert_balanced(1945, rows=640, queries=150, profile='noisy')

