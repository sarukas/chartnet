//! The network. Every weight here was picked by hand; nothing was trained.
//!
//! Shape: 5 inputs -> 8 ReLU -> 2 ReLU -> 2 logits -> softmax.
//!
//! * Layer 1 builds soft threshold detectors. A pair of units
//!   `relu(k(v - t) + .5)` and `relu(k(v - t) - .5)` subtracts to a ramp
//!   that goes from 0 to 1 around `t` over a width of `1/k`.
//! * Layer 2 is two soft AND gates: `relu(sum of n terms - (n - 1))`.
//! * Layer 3 ORs the gates into `[bar, line]` logits.
//!
//! `python/prototype.py` holds the same weights; `tests/parity.rs` checks
//! that the two implementations agree.

pub const N_IN: usize = 5;
pub const N_H1: usize = 8;
pub const N_H2: usize = 2;
pub const N_OUT: usize = 2;

pub const INPUTS: [&str; N_IN] = ["temporal", "numeric", "categorical", "spread", "uniqueness"];
pub const CLASSES: [&str; N_OUT] = ["bar", "line"];

/// Ramp slope on spread: width 0.05, about half an octave of distinct values.
const K_S: f64 = 20.0;
/// Ramp slope on uniqueness: width 0.1.
const K_U: f64 = 10.0;
// Ramp centres sit between the last "bar" value and the first "line" value.
/// log2(3.5) / 10: a temporal x reads as a trend from 4 points.
const T_TEMPORAL: f64 = 0.180_735_492_205_760_4;
/// log2(11.5) / 10: a numeric x needs 12 points to read as a curve.
const T_NUMERIC: f64 = 0.352_356_195_605_701_3;
/// ... and at most about 5 series (y values per x).
const T_UNIQUE: f64 = 0.15;

#[rustfmt::skip]
pub const W1: [[f64; N_IN]; N_H1] = [
    // temp num   cat   spread uniq
    [0.0,  0.0,  0.0,  K_S,   0.0], // h0 temporal-spread ramp, lower knee
    [0.0,  0.0,  0.0,  K_S,   0.0], // h1 temporal-spread ramp, upper knee
    [0.0,  0.0,  0.0,  K_S,   0.0], // h2 numeric-spread ramp, lower knee
    [0.0,  0.0,  0.0,  K_S,   0.0], // h3 numeric-spread ramp, upper knee
    [0.0,  0.0,  0.0,  0.0,   K_U], // h4 uniqueness ramp, lower knee
    [0.0,  0.0,  0.0,  0.0,   K_U], // h5 uniqueness ramp, upper knee
    [1.0,  0.0, -1.0,  0.0,   0.0], // h6 temporal (categorical inhibits)
    [0.0,  1.0, -1.0,  0.0,   0.0], // h7 numeric  (categorical inhibits)
];
pub const B1: [f64; N_H1] = [
    -K_S * T_TEMPORAL + 0.5,
    -K_S * T_TEMPORAL - 0.5,
    -K_S * T_NUMERIC + 0.5,
    -K_S * T_NUMERIC - 0.5,
    -K_U * T_UNIQUE + 0.5,
    -K_U * T_UNIQUE - 0.5,
    0.0,
    0.0,
];

#[rustfmt::skip]
pub const W2: [[f64; N_H1]; N_H2] = [
    // h0   h1    h2    h3    h4    h5    h6   h7
    [1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  1.0, 0.0], // a0 = temporal AND enough points
    [0.0,  0.0,  1.0, -1.0,  1.0, -1.0,  0.0, 1.0], // a1 = numeric AND enough points AND unique
];
pub const B2: [f64; N_H2] = [-1.0, -2.0];

/// Output gain: a fully-on gate gives logits of -3/+3, about 99.8% confidence.
const GAIN: f64 = 6.0;
pub const W3: [[f64; N_H2]; N_OUT] = [[-GAIN, -GAIN], [GAIN, GAIN]];
pub const B3: [f64; N_OUT] = [GAIN / 2.0, -GAIN / 2.0];

/// Every intermediate value of one forward pass, kept for `--explain`.
#[derive(Debug, Clone)]
pub struct Trace {
    pub h1: [f64; N_H1],
    pub h2: [f64; N_H2],
    pub logits: [f64; N_OUT],
    pub probs: [f64; N_OUT],
}

impl Trace {
    /// Index of the most probable class.
    pub fn best(&self) -> usize {
        (0..N_OUT).fold(0, |best, i| if self.probs[i] > self.probs[best] { i } else { best })
    }
}

fn affine<const I: usize, const O: usize>(w: &[[f64; I]; O], b: &[f64; O], x: &[f64; I]) -> [f64; O] {
    let mut out = *b;
    for (o, row) in out.iter_mut().zip(w) {
        *o += row.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
    }
    out
}

fn relu<const N: usize>(v: [f64; N]) -> [f64; N] {
    v.map(|x| x.max(0.0))
}

fn softmax<const N: usize>(z: [f64; N]) -> [f64; N] {
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e = z.map(|v| (v - max).exp());
    let sum: f64 = e.iter().sum();
    e.map(|v| v / sum)
}

pub fn forward(x: &[f64; N_IN]) -> Trace {
    let h1 = relu(affine(&W1, &B1, x));
    let h2 = relu(affine(&W2, &B2, &h1));
    let logits = affine(&W3, &B3, &h2);
    Trace { h1, h2, logits, probs: softmax(logits) }
}
