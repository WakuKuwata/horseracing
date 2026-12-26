"""numpy だけで書いた、小さな自動の傾き計算(2026-12-25・研究用)。必要な演算だけを持つ。

`T` は値と、親へ傾きを返す関数を持つ。`back(loss_slopes)` で、使った重みの `g` に傾きがたまる。
"""

from __future__ import annotations

import numpy as np


class T:
    __slots__ = ("v", "g", "up")

    def __init__(self, v, up=()):
        self.v, self.g, self.up = v, None, up

    def add(self, g):
        self.g = g if self.g is None else self.g + g


def back(tops):
    """`tops`: [(T, slope of the loss at it)]. Walks every T once, children before parents."""
    order, seen = [], set()

    def visit(t):
        todo = [(t, iter(t.up))]
        seen.add(id(t))
        while todo:
            node, parents = todo[-1]
            for p, _ in parents:
                if id(p) not in seen:
                    seen.add(id(p))
                    todo.append((p, iter(p.up)))
                    break
            else:
                order.append(node)
                todo.pop()

    for t, g in tops:
        t.add(g)
        if id(t) not in seen:
            visit(t)
    for t in reversed(order):
        if t.g is not None:
            for p, f in t.up:
                p.add(f(t.g))
            if t.up:
                t.g = None  # only the weights keep theirs


def dot(a, w):
    """a (..., d) times a weight w (d, k)."""
    d, k = w.v.shape
    return T(a.v @ w.v, ((a, lambda g: g @ w.v.T), (w, lambda g: a.v.reshape(-1, d).T @ g.reshape(-1, k))))


def inner(a, b):
    """Batched matrices: (..., i, j) x (..., j, k)."""
    turn = lambda x: np.swapaxes(x, -1, -2)  # noqa: E731
    return T(a.v @ b.v, ((a, lambda g: g @ turn(b.v)), (b, lambda g: turn(a.v) @ g)))


def plus(a, b):
    """Same shape, or b a vector of the last axis."""
    if a.v.shape == b.v.shape:
        return T(a.v + b.v, ((a, lambda g: g), (b, lambda g: g)))
    return T(a.v + b.v, ((a, lambda g: g), (b, lambda g: g.reshape(-1, g.shape[-1]).sum(0))))


def relu(a):
    on = a.v > 0
    return T(a.v * on, ((a, lambda g: g * on),))


def times(a, mask):
    """a constant factor (dropout, a mask, a scale)."""
    return T(a.v * mask, ((a, lambda g: g * mask),))


def shape(a, *to):
    return T(a.v.reshape(to), ((a, lambda g: g.reshape(a.v.shape)),))


def turn(a, *axes):
    return T(a.v.transpose(axes), ((a, lambda g: g.transpose(np.argsort(axes))),))


def beside(*parts):
    """Concatenate on the last axis."""
    ends = np.cumsum([0, *(p.v.shape[-1] for p in parts)])
    return T(np.concatenate([p.v for p in parts], axis=-1), tuple((p, (lambda i, j: lambda g: g[..., i:j])(i, j)) for p, i, j in zip(parts, ends[:-1], ends[1:], strict=True)))


def older(a):
    """(n, runs, k): the run before each run (zero after the last)."""
    def slope(g):
        out = np.zeros_like(g)
        out[:, 1:] = g[:, :-1]
        return out
    v = np.zeros_like(a.v)
    v[:, :-1] = a.v[:, 1:]
    return T(v, ((a, slope),))


def shares(a, there):
    """Softmax over the last axis among the places where `there` (all zero where there is none)."""
    v = np.where(there, a.v, -1e9)
    e = np.exp(v - v.max(-1, keepdims=True)) * there
    p = (e / np.maximum(e.sum(-1, keepdims=True), 1e-9)).astype(a.v.dtype)
    return T(p, ((a, lambda g: p * (g - (g * p).sum(-1, keepdims=True))),))


def mean_of(a, first, size):
    """(n, k): every row gets the mean of its race."""
    scale = size[:, None].astype(a.v.dtype)
    f = lambda x: np.repeat(np.add.reduceat(x, first, axis=0) / scale, size, axis=0)  # noqa: E731
    return T(f(a.v), ((a, f),))


def seats(first, size):
    """(race of each row, its seat, races x widest: whether taken)."""
    race = np.repeat(np.arange(len(size)), size)
    seat = np.arange(size.sum()) - np.repeat(first, size)
    there = np.arange(size.max())[None, :] < size[:, None]
    return race, seat, there


def seated(a, at):
    race, seat, there = at
    v = np.zeros((*there.shape, a.v.shape[-1]), a.v.dtype)
    v[race, seat] = a.v
    return T(v, ((a, lambda g: g[race, seat]),))


def unseated(a, at):
    race, seat, _ = at

    def slope(g):
        out = np.zeros_like(a.v)
        out[race, seat] = g
        return out
    return T(a.v[race, seat], ((a, slope),))
