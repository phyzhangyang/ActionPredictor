"""Thermal action data and independent positive Bernstein fits."""
import numpy as np
from scipy.optimize import nnls

from .Action import _action, _bernstein_terms


def _archive(path):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a NumPy archive (.npz)")
    return archive


def _bounds(tc, tmin):
    tc, tmin = np.asarray(tc, float), np.asarray(tmin, float)
    if tc.shape != tmin.shape or not np.all((0 <= tmin) & (tmin < tc) & np.isfinite(tc)):
        raise ValueError("Require finite temperatures with 0 <= tmin < tc")
    return tc, tmin


def _scale(scale, n):
    a = np.asarray(scale, float)
    if a.shape == (n,):
        a = a[:, None]
    if a.shape not in ((n, 1), (n, 7)) or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("scale must be positive and finite with shape (N,), (N,1) or (N,7)")
    return a


class Curves:
    """One model input vector and one temperature grid per transition."""

    def __init__(self, params, tc, tmin, temp, target, *, mask=None, split=None,
                 scale=None, quantity="S3/T"):
        self.params = np.asarray(params, float)
        if self.params.ndim != 2 or not self.params.size or not np.isfinite(self.params).all():
            raise ValueError("params must be a nonempty finite (N,D) array")
        n = len(self.params)
        self.tc, self.tmin = _bounds(tc, tmin)
        if self.tc.shape != (n,) or self.tmin.shape != (n,):
            raise ValueError("tc and tmin must each have shape (N,)")
        t, b = np.asarray(temp, float), np.asarray(target, float)
        if t.ndim != 2 or t.shape != b.shape or len(t) != n or not t.size:
            raise ValueError("temp and target must have the same (N,M) shape")
        if mask is None:
            mask = ~np.isnan(b)
        mask = np.asarray(mask)
        if mask.shape != t.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("mask must have the same shape as temp and contain only 0 or 1")
        mask = mask.astype(bool)
        ok = ((t > self.tmin[:, None]) & (t < self.tc[:, None]) & (b > 0) & np.isfinite(b))
        if (mask & ~ok).any():
            i, j = np.argwhere(mask & ~ok)[0]
            raise ValueError(f"Invalid node [{i},{j}]. Require tmin < T < tc and finite positive action")
        if quantity not in ("S3/T", "S3"):
            raise ValueError("quantity must be S3/T or S3")
        order = np.argsort(np.where(mask, t, np.inf), axis=1)
        self.mask = np.take_along_axis(mask, order, axis=1)
        self.temp = np.take_along_axis(t, order, axis=1)
        self.target = np.take_along_axis(b, order, axis=1)
        self.temp[~self.mask] = np.nan
        self.target[~self.mask] = np.nan
        if quantity == "S3":
            self.target /= self.temp
            if not np.all(np.isfinite(self.target[self.mask]) & (self.target[self.mask] > 0)):
                raise ValueError("Invalid S3/T after conversion")
        if (np.diff(self.temp) == 0).any():
            raise ValueError("Repeated temperature on a curve")
        self.scale = None if scale is None else _scale(scale, n)
        self.split = None
        if split is not None:
            split = np.asarray(split)
            if split.shape != (n,) or not np.isin(split, [0, 1, 2]).all():
                raise ValueError("split must have one label per curve (0 train, 1 validation, 2 test)")
            self.split = split.astype(np.int8)

    @classmethod
    def from_curves(cls, params, tc, tmin, curves, **kwargs):
        """Accept a sequence of two-column arrays with unequal numbers of nodes."""
        rows = [np.asarray(row, float) for row in curves]
        if not rows or any(a.ndim != 2 or a.shape[1] != 2 for a in rows):
            raise ValueError("Each curve must have two columns (temperature, action)")
        grid = np.full((len(rows), max(map(len, rows)), 2), np.nan)
        for i, a in enumerate(rows):
            grid[i, :len(a)] = a
        return cls(params, tc, tmin, grid[:, :, 0], grid[:, :, 1], **kwargs)

    def save(self, path):
        """Store canonical S3/T values, without pickled objects."""
        with open(path, "wb") as f:
            np.savez_compressed(f, **{k: v for k, v in vars(self).items() if v is not None})

    @classmethod
    def load(cls, path, *, quantity="S3/T"):
        with _archive(path) as f:
            required = ("params", "tc", "tmin", "temp", "target")
            missing = set(required).difference(f.files)
            if missing:
                raise ValueError("Missing arrays: " + ", ".join(sorted(missing)))
            arrays = {k: f[k] for k in required + ("mask", "split", "scale") if k in f}
            if "mask" not in arrays and "valid" in f:
                arrays["mask"] = f["valid"]
        return cls(**arrays, quantity=quantity)

    def partition(self, seed=42):
        """Keep identical model inputs together, including repeated simulations."""
        _, group = np.unique(self.params, axis=0, return_inverse=True)
        group = group.ravel()
        n = int(group.max()) + 1
        if self.split is None:
            if n < 3:
                raise ValueError("Automatic splitting needs at least three distinct model inputs")
            k = max(1, round(.1*n))
            labels = np.zeros(n, dtype=np.int8)
            order = np.random.default_rng(seed).permutation(n)
            labels[order[:k]], labels[order[k:2*k]] = 1, 2
            return labels[group]
        labels = np.empty(n, dtype=np.int8)
        labels[group] = self.split
        if not np.array_equal(labels[group], self.split):
            raise ValueError("Identical model inputs cannot occur in different splits")
        return self.split


def evaluate(coefficients, tc, tmin, T, *, power=0.):
    """Reconstruct S3/T for a single curve at one or more interior temperatures."""
    tc, tmin = _bounds(float(tc), float(tmin))
    t, c = np.asarray(T, float), np.asarray(coefficients, float)
    if not np.all((t > tmin) & (t < tc)):
        raise ValueError("Require tmin < T < tc")
    if c.shape != (7,) or not np.all(np.isfinite(c) & (c >= 0)) or not c.any():
        raise ValueError("Expected seven finite nonnegative coefficients, at least one positive")
    if not np.isfinite(power) or power < 0:
        raise ValueError("power must be finite and nonnegative")
    return _action(c, tc, tmin, t, power)


def _nodes(data, rows, power):
    """Build the log target after removing the endpoint factor."""
    mask = data.mask[rows]
    tc, tm = data.tc[rows, None], data.tmin[rows, None]
    t = np.where(mask, data.temp[rows], tm + .5*(tc-tm))
    b = np.where(mask, data.target[rows], 1.)
    if not np.isfinite(power) or power < 0:
        raise ValueError("power must be finite and nonnegative")
    u, v = (t-tm)/(tc-tm), (tc-t)/(tc-tm)
    log_factor = np.log(tc/t) + power*np.log(u) - 2*np.log(v)
    return _bernstein_terms(u, v), np.log(b)-log_factor


def _weights(data, rows):
    """Equal total weight per curve. Mix relative and integrated L2 weights."""
    t, b, mask = data.temp[rows], data.target[rows], data.mask[rows]
    band = mask & (b >= 1) & (b <= 1000)
    w = mask + 3.*band
    w /= w.sum(1, keepdims=True)
    for i in np.flatnonzero(band.sum(1) >= 4):
        use = band[i]
        dt = np.diff(t[i, use])
        amp = np.r_[dt[0], dt[:-1]+dt[1:], dt[-1]] * b[i, use]**2
        w[i] *= .35
        w[i, use] += .65*amp/amp.sum()
    return w


def fit(data, *, power=0.):
    """Fit each curve independently by nonnegative relative least squares."""
    if not np.isfinite(power) or power < 0:
        raise ValueError("power must be finite and nonnegative")
    rows = np.flatnonzero(data.mask.sum(1) >= 4)
    coeff = np.full((len(data.params), 7), np.nan)
    for start in range(0, len(rows), 1024):
        idx = rows[start:start+1024]
        design, y = _nodes(data, idx, power)
        root = np.sqrt(_weights(data, idx))
        for i, row in enumerate(idx):
            a = design[i] * (root[i]*np.exp(-y[i]))[:, None]
            norms = np.max(a, axis=0)
            if not np.all(np.isfinite(norms) & (norms > 0)):
                raise ValueError(f"Ill-conditioned fit on curve {row}. Check nodes and endpoints")
            c, _ = nnls(a/norms, root[i], maxiter=300)
            coeff[row] = c/norms
    return coeff


def errors(data, coefficients, *, power=0., window=(1., 1000.)):
    """Trapezoidal relative L2 per curve. NaN denotes insufficient coverage."""
    coeff = np.asarray(coefficients, float)
    if coeff.shape != (len(data.params), 7):
        raise ValueError("Expected a coefficient matrix of shape (N,7)")
    lo, hi = window
    if not 0 <= lo < hi:
        raise ValueError("Invalid action window")
    inside = data.mask & (data.target >= lo) & (data.target <= hi)
    result = np.full(len(coeff), np.nan)
    for i in np.flatnonzero(inside.sum(1) >= 4):
        t, b = data.temp[i, inside[i]], data.target[i, inside[i]]
        pred = evaluate(coeff[i], data.tc[i], data.tmin[i], t, power=power)
        dt = np.diff(t)
        w = np.r_[dt[0], dt[:-1]+dt[1:], dt[-1]]
        result[i] = np.sqrt(np.dot(w, (pred-b)**2) / np.dot(w, b**2))
    return result


def summarize(relative_l2):
    """Report coverage separately from the pass count."""
    values = np.asarray(relative_l2)
    eligible = values[~np.isnan(values)]
    q = np.percentile(eligible, [50, 90]).tolist() if len(eligible) else [None, None]
    return dict(total=len(values), eligible=len(eligible), passed=int((eligible <= .1).sum()),
                median=q[0], p90=q[1])
