"""Compressed classifier (initial implementation).

The gateway ships one prototype slot per operating condition it was qualified
for, which keeps the artifact at a handful of bytes for any number of rows.
"""

_CLASSES = 2
_DIM = 8
_MAGIC = b"MX0"


def fit(samples):
    totals = [[0.0] * _DIM for _ in range(_CLASSES)]
    counts = [0] * _CLASSES
    for vector, label in samples:
        label = int(label)
        if label < 0 or label >= _CLASSES:
            continue
        values = [float(value) for value in vector]
        if len(values) != _DIM:
            continue
        counts[label] += 1
        for index in range(_DIM):
            totals[label][index] += values[index]
    masks = bytearray()
    for label in range(_CLASSES):
        bits = 0
        share = counts[label] or 1
        for index in range(_DIM):
            if counts[label] and totals[label][index] / share >= 0.0:
                bits |= 1 << index
        masks.append(bits)
    seen = bytes(1 if count else 0 for count in counts)
    return {"masks": bytes(masks), "seen": seen}


def score(model, queries):
    masks = model["masks"]
    seen = model["seen"]
    out = []
    for query in queries:
        vector = [float(value) for value in query]
        best = None
        best_label = 0
        for label in range(_CLASSES):
            if not seen[label]:
                continue
            bits = masks[label]
            distance = 0.0
            for index in range(_DIM):
                prototype = 1.0 if (bits >> index) & 1 else -1.0
                gap = vector[index] - prototype
                distance += gap * gap
            if best is None or distance < best:
                best = distance
                best_label = label
        out.append(best_label)
    return out


def serialize(model):
    return _MAGIC + model["masks"] + model["seen"]


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported prototype table")
    return {"masks": data[3:3 + _CLASSES], "seen": data[3 + _CLASSES:3 + 2 * _CLASSES]}
