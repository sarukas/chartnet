"""Building blocks shared by the two hand-wired networks."""
import numpy as np


class Layer:
    """A ReLU layer that is built unit by unit, with named units.

    Inputs are named too, so a weight is written as {input name: value}.
    `inputs` is a list of names, or a lookup {name: position} as made by
    `join`, for a layer that reads several earlier layers at once.

    With share=True, a unit that has the weights and bias of an earlier
    one is not built again: its name becomes a second name of that unit.
    Neighbouring steps share a unit this way: the upper unit of "at least
    2" is the lower unit of "at least 3".
    """

    def __init__(self, inputs, share=False):
        self.inputs = inputs if isinstance(inputs, dict) else {name: i for i, name in enumerate(inputs)}
        self.width = max(self.inputs.values()) + 1
        self.share = share
        self.names, self.rows, self.bias, self.lookup = [], [], [], {}

    def unit(self, name, weights, bias=0.0):
        row = np.zeros(self.width)
        for k, v in weights.items():
            row[self.inputs[k]] += v
        if self.share:
            for i, (other, b) in enumerate(zip(self.rows, self.bias)):
                if b == bias and np.array_equal(other, row):
                    self.lookup[name] = i
                    return
        self.lookup[name] = len(self.names)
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


def join(*layers):
    """The lookup of several layers side by side: what a later layer sees
    when it reads all of them (a skip connection)."""
    out, offset = {}, 0
    for layer in layers:
        for name, i in layer.lookup.items():
            assert name not in out, name
            out[name] = offset + i
        offset += len(layer.names)
    return out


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
    """A linear layer over the units of `layer` (or over a lookup made by
    `join`): one {unit: weight} per output."""
    lookup = layer if isinstance(layer, dict) else layer.lookup
    W = np.zeros((len(rows), max(lookup.values()) + 1))
    for i, weights in enumerate(rows):
        for k, v in weights.items():
            W[i, lookup[k]] += v
    return W


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()
