"""Building blocks shared by the two hand-wired networks."""
import numpy as np


class Layer:
    """A ReLU layer that is built unit by unit, with named units.

    Inputs are named too, so a weight is written as {input name: value}.
    """

    def __init__(self, inputs):
        self.inputs = list(inputs)
        self.names, self.rows, self.bias = [], [], []

    def unit(self, name, weights, bias=0.0):
        row = np.zeros(len(self.inputs))
        for k, v in weights.items():
            row[self.inputs.index(k)] += v
        self.names.append(name)
        self.rows.append(row)
        self.bias.append(bias)

    def ramp(self, name, weights, centre, slope):
        """Two units whose difference rises from 0 to 1 around centre,
        over a width of 1/slope."""
        w = {k: v * slope for k, v in weights.items()}
        self.unit(name + "+", w, -slope * centre + 0.5)
        self.unit(name + "-", w, -slope * centre - 0.5)

    def at_least(self, name, weights, k):
        """A ramp for whole numbers: 1 if the weighted count is >= k, else 0."""
        self.ramp(name, weights, k - 0.5, 1.0)

    def freeze(self):
        self.W, self.b = np.array(self.rows), np.array(self.bias)
        return self

    def __call__(self, x):
        return np.maximum(x @ self.W.T + self.b, 0)


def r(name, sign=1.0):
    """Weights that read a ramp of the previous layer."""
    return {name + "+": sign, name + "-": -sign}


def merge(*dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def read_out(layer, rows):
    """A linear layer over the units of `layer`: one {unit: weight} per output."""
    W = np.zeros((len(rows), len(layer.names)))
    for i, weights in enumerate(rows):
        for k, v in weights.items():
            W[i, layer.names.index(k)] += v
    return W


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()
