"""Compressed four-condition, eight-dimensional sensor classifier.

The gateway artifact must stay at a handful of tens of bytes even after the
operating-condition count grows from two to four.  The model is a nearest
prototype classifier: ``fit`` estimates one mean vector per condition from the
labelled samples, and ``serialize`` stores the four prototypes as packed
fixed-point coordinates with one shared quantization step.

Wire layout (big-endian), exactly 39 bytes:

    offset  size  field
    0       3     magic ``b"CM4"``
    3       4     quantization step as float32 (dequantized coordinate unit)
    7       32    4 classes * 8 dimensions, one signed byte each (q in [-128,127])

A restored model scores every query by Euclidean distance to the
dequantized prototypes, which is the Bayes-optimal rule for the
isotropic Gaussian sensor noise used to build the workloads.
"""

import struct

_CLASSES = 4
_DIM = 8
_MAGIC = b"CM4"
_MAGIC_LEN = 3
_STEP_LEN = 4
_COORD_COUNT = _CLASSES * _DIM
_HEADER_LEN = _MAGIC_LEN + _STEP_LEN
SERIALIZED_SIZE = _HEADER_LEN + _COORD_COUNT  # 39 bytes, well under the 48 B cap

# Signed-byte quantization range.  The positive endpoint is 127 so that the
# largest fitted coordinate maps to q == 127 without clipping.
_Q_MAX = 127
_Q_MIN = -128


def _decode_prototypes(q, step):
    """Turn packed signed bytes back into the four dequantized vectors."""
    prototypes = []
    cursor = 0
    for _label in range(_CLASSES):
        row = []
        for _index in range(_DIM):
            byte = q[cursor]
            cursor += 1
            signed = byte - 256 if byte >= 128 else byte
            row.append(signed * step)
        prototypes.append(row)
    return prototypes


def fit(samples):
    """Estimate the four class prototypes from ``(vector, label)`` samples."""
    totals = [[0.0] * _DIM for _ in range(_CLASSES)]
    counts = [0] * _CLASSES

    for vector, label in samples:
        try:
            label = int(label)
        except (TypeError, ValueError):
            continue
        if label < 0 or label >= _CLASSES:
            continue
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError):
            continue
        if len(values) != _DIM:
            continue
        counts[label] += 1
        total = totals[label]
        for index in range(_DIM):
            total[index] += values[index]

    means = []
    for label in range(_CLASSES):
        if counts[label]:
            share = counts[label]
            means.append([totals[label][index] / share for index in range(_DIM)])
        else:
            # No observations for this condition: keep a neutral origin
            # prototype.  Such a class cannot be part of a workload that
            # labels every query from the same four-class generation scheme.
            means.append([0.0] * _DIM)

    max_abs = 0.0
    for row in means:
        for value in row:
            magnitude = abs(value)
            if magnitude > max_abs:
                max_abs = magnitude

    # Choose the step so the coordinate with the largest magnitude uses the
    # full signed-byte range.  Round-trip the step through float32 here so the
    # quantizer and the decoder agree bit-for-bit on the dequantization unit.
    if max_abs > 0.0 and max_abs == max_abs:
        raw_step = max_abs / _Q_MAX
    else:
        raw_step = 1.0
    step = struct.unpack(">f", struct.pack(">f", raw_step))[0]
    if not step > 0.0:  # pragma: no cover - defensive
        step = 1.0

    quantized = bytearray(_COORD_COUNT)
    cursor = 0
    for row in means:
        for value in row:
            q = int(round(value / step))
            if q > _Q_MAX:
                q = _Q_MAX
            elif q < _Q_MIN:
                q = _Q_MIN
            quantized[cursor] = q & 0xFF
            cursor += 1

    prototypes = _decode_prototypes(quantized, step)
    return {
        "means": means,
        "q": bytes(quantized),
        "step": step,
        "protos": prototypes,
        "counts": counts,
    }


def serialize(model):
    """Encode a fitted model as the compact fixed-layout artifact."""
    q = model["q"]
    step = float(model["step"])
    if len(q) != _COORD_COUNT:
        raise ValueError("model does not contain %d quantized coordinates" % _COORD_COUNT)
    return _MAGIC + struct.pack(">f", step) + q


def deserialize(data):
    """Decode an artifact produced by :func:`serialize` back into a model."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("serialized model must be bytes")
    data = bytes(data)
    if len(data) != SERIALIZED_SIZE:
        raise ValueError("unsupported model size: %d bytes" % len(data))
    if data[:_MAGIC_LEN] != _MAGIC:
        raise ValueError("unsupported prototype table magic")
    step = struct.unpack(">f", data[_MAGIC_LEN:_HEADER_LEN])[0]
    if not step > 0.0 or not (step == step):
        raise ValueError("invalid quantization step")
    q = data[_HEADER_LEN:SERIALIZED_SIZE]
    return {"protos": _decode_prototypes(q, step), "step": step, "q": q}


def score(model, queries):
    """Assign every query to the nearest restored prototype.

    Returns a list of ``int`` labels in ``[0, _CLASSES)`` with one answer per
    query, in input order.
    """
    prototypes = model.get("protos")
    if prototypes is None:
        # Tolerate a raw fitted model that was never serialized.
        prototypes = _decode_prototypes(model["q"], float(model["step"]))

    answers = []
    for query in queries:
        vector = [float(value) for value in query]
        best_label = 0
        best_distance = float("inf")
        for label in range(_CLASSES):
            prototype = prototypes[label]
            distance = 0.0
            for index in range(_DIM):
                gap = vector[index] - prototype[index]
                distance += gap * gap
            if distance < best_distance:
                best_distance = distance
                best_label = label
        answers.append(best_label)
    return answers
