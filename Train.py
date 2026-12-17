"""NumPy SiLU network trained end to end on log action curves."""
import json
import numpy as np
from scipy.special import expit

from .Fit import _archive, _bounds, _nodes, _scale, _weights, errors, evaluate, summarize


def _features(params, tc, tm, units):
    if not units.size:
        return params
    ratio = tm/tc
    return np.column_stack((params, np.arcsinh(params/units), np.log(tc),
                            ratio, np.sqrt(ratio), np.log((tc-tm)/tc), tm == 0))


def _forward(weights, x):
    h = [x]
    deriv = []
    for i in (0, 1):
        z = h[-1] @ weights[f"w{i}"].T + weights[f"b{i}"]
        s = expit(z)
        h.append(z*s)
        deriv.append(s + h[-1]*(1-s))
    return h[-1] @ weights["w2"].T + weights["b2"], h, deriv


class Model:
    """A saved predictor needs the same input columns and units used for training."""

    def __init__(self, weights, power, scale_size, report):
        self.weights = weights
        self.power = float(power)
        self.scale_size = int(scale_size)
        self.report = report

    def coefficients(self, params, tc, tmin, *, scale=None):
        p = np.asarray(params, float)
        single = p.ndim == 1
        if single:
            p = p[None, :]
        if p.ndim != 2 or not np.isfinite(p).all():
            raise ValueError("Provide one finite input vector or an (N,D) array")
        tc, tm = _bounds(np.atleast_1d(tc), np.atleast_1d(tmin))
        if tc.shape != (len(p),) or tm.shape != (len(p),):
            raise ValueError("Provide one tc and tmin per input vector")
        if self.scale_size:
            if scale is None:
                raise ValueError("This network needs the same scale convention used for training")
            factor = _scale(np.asarray(scale).reshape(1, -1) if single else scale, len(p))
            if factor.shape[1] != self.scale_size:
                raise ValueError(f"Expected {self.scale_size} scale value(s) per curve")
        else:
            if scale is not None:
                raise ValueError("This network was trained without a scale")
            factor = 1.
        w = self.weights
        if p.shape[1] != self.report["inputs"]:
            raise ValueError(f"Expected {self.report['inputs']} model input columns")
        raw = _features(p, tc, tm, w["units"])
        x = ((raw-w["mean"])/w["std"]).astype(np.float32)
        z, _, _ = _forward(w, x)
        c = np.exp(z.astype(float) + w["bias"])*factor
        if not np.all(np.isfinite(c) & (c > 0)):
            raise ValueError("Nonfinite or zero coefficients. Check the network input range")
        return c[0] if single else c

    def predict(self, params, tc, tmin, T, *, scale=None):
        """Predict S3/T on a scalar or array of temperatures for one potential."""
        c = self.coefficients(params, tc, tmin, scale=scale)
        return evaluate(c, tc, tmin, T, power=self.power)

    def score(self, data, *, window=(1., 1000.)):
        """Score all supplied curves, regardless of any split labels."""
        c = self.coefficients(data.params, data.tc, data.tmin, scale=data.scale)
        return summarize(errors(data, c, power=self.power, window=window))

    def save(self, path):
        with open(path, "wb") as f:
            np.savez_compressed(f, **self.weights, power=self.power, scale_size=self.scale_size,
                                report=json.dumps(self.report, allow_nan=False), version=1)

    @classmethod
    def load(cls, path):
        with _archive(path) as f:
            if "version" not in f or f["version"].shape != () or f["version"] != 1:
                raise ValueError("Expected network weights from train (format 1)")
            keys = ("mean", "std", "units", "bias", "w0", "b0", "w1", "b1", "w2", "b2")
            try:
                weights = {k: f[k] for k in keys}
                model = cls(weights, f["power"], f["scale_size"], json.loads(str(f["report"])))
                inputs, width = model.report["inputs"], model.report["width"]
                n = inputs if model.report["features_only"] else 2*inputs+5
                shapes = ((n,), (n,), (0 if model.report["features_only"] else inputs,), (),
                          (width,n), (width,), (width,width), (width,), (7,width), (7,))
                if (inputs < 1 or width < 1 or not np.isfinite(model.power) or model.power < 0
                        or model.scale_size not in (0, 1, 7)
                        or any(weights[k].shape != shape or not np.isfinite(weights[k]).all()
                               for k, shape in zip(keys, shapes))
                        or (weights["std"] <= 0).any() or (weights["units"] <= 0).any()):
                    raise ValueError("Inconsistent network dimensions or values")
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                raise ValueError("Invalid or incomplete trained network archive") from exc
        return model


def _objective(weights, x, design, target, weight, backward=True):
    """Smooth L1 in log space, with a stable log of the Bernstein sum."""
    z, h, deriv = _forward(weights, x)
    shift = z.max(1, keepdims=True)
    c = np.exp(z-shift)
    poly = np.einsum("ijk,ik->ij", design, c)
    residual = np.log(poly) + shift - target
    slope = np.clip(residual/.05, -1, 1)
    loss = float(np.sum(weight*slope*(residual-.025*slope)) / len(x))
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite curve loss. Check inputs and coefficient scales")
    if not backward:
        return loss
    delta = np.einsum("ijk,ij->ik", design, weight*slope/poly)*c/len(x)
    grad = {}
    for i in (2, 1, 0):
        grad[f"b{i}"] = delta.sum(0)
        grad[f"w{i}"] = delta.T @ h[i]
        if i:
            delta = (delta @ weights[f"w{i}"])*deriv[i-1]
    return loss, grad


def _prepare(data, rows, n_train, power, features_only):
    p = data.params[rows]
    units = np.empty(0) if features_only else .01*np.mean(np.abs(p[:n_train]), axis=0)
    units[units == 0] = 1.
    raw = _features(p, data.tc[rows], data.tmin[rows], units)
    mean, std = raw[:n_train].mean(0), raw[:n_train].std(0)
    std[std < 1.e-12] = 1.
    design, y = _nodes(data, rows, power)
    if data.scale is not None:
        design *= data.scale[rows, None, :]
        norm = design.sum(2)
        design /= norm[:, :, None]
        y -= np.log(norm)
    bias = float(np.median(y[:n_train][data.mask[rows[:n_train]]]))
    arrays = [(raw-mean)/std, design, y-bias, _weights(data, rows)]
    return [a.astype(np.float32) for a in arrays], dict(mean=mean, std=std, bias=bias, units=units)


def _optimize(arrays, n, epochs, width, batch_size, seed, verbose):
    rng = np.random.default_rng(seed)
    weights = {}
    sizes = (arrays[0].shape[1], width, width, 7)
    for i, (left, right) in enumerate(zip(sizes, sizes[1:])):
        bound = left**-.5
        weights[f"w{i}"] = rng.uniform(-bound, bound, (right, left)).astype(np.float32)
        weights[f"b{i}"] = rng.uniform(-bound, bound, right).astype(np.float32)
    m = {k: np.zeros_like(w) for k, w in weights.items()}
    v = {k: np.zeros_like(w) for k, w in weights.items()}
    best, step = np.inf, 0
    for epoch in range(1, epochs+1):
        order = rng.permutation(n)
        lr = float(.00003 + .00297*(1+np.cos(np.pi*(epoch-1)/epochs))/2)
        for start in range(0, n, batch_size):
            idx = order[start:start+batch_size]
            _, grad = _objective(weights, *(a[idx] for a in arrays))
            step += 1
            norm2 = sum(float(np.vdot(g, g)) for g in grad.values())
            clip = min(1., 5./(norm2**.5+1.e-6))
            # AdamW with global gradient clipping.
            for key, w in weights.items():
                g = grad[key]*clip
                m[key] *= .9
                m[key] += .1*g
                v[key] *= .999
                v[key] += .001*g*g
                w *= 1.-lr*1.e-5
                w -= (lr/(1.-.9**step))*m[key]/(np.sqrt(v[key]/(1.-.999**step))+1.e-8)
        val = _objective(weights, *(a[n:] for a in arrays), backward=False)
        if val < best:
            best, best_epoch = val, epoch
            snapshot = {k: w.copy() for k, w in weights.items()}
        if verbose and (epoch in (1, epochs) or epoch % 50 == 0):
            print(f"Epoch {epoch}/{epochs}   best validation loss {best:.6g}", flush=True)
    return snapshot, best_epoch, best


def train(data, *, epochs=500, width=96, batch_size=256, seed=1701, power=0.,
          features_only=False, verbose=False):
    """Train on complete curves. Snapshot selection uses validation loss only."""
    if any(not isinstance(x, int) or x < 1 for x in (epochs, width, batch_size)):
        raise ValueError("epochs, width and batch_size must be positive integers")
    # Changing the initialization seed must never reshuffle the held-out curves.
    split = data.partition()
    usable = data.mask.sum(1) >= 4
    tr, val = [np.flatnonzero((split == j) & usable) for j in (0, 1)]
    if not len(tr) or not len(val):
        raise ValueError("Training and validation each need curves with >= 4 valid nodes")
    arrays, stats = _prepare(data, np.r_[tr, val], len(tr), power, features_only)
    weights, epoch, loss = _optimize(arrays, len(tr), epochs, width, batch_size, seed, verbose)
    weights.update(stats)
    scale_size = 0 if data.scale is None else data.scale.shape[1]
    info = dict(inputs=data.params.shape[1], features_only=features_only, power=float(power),
                scale_size=scale_size, seed=seed, epochs=epochs,
                width=width, batch_size=batch_size, best_epoch=epoch, validation_loss=loss,
                training_curves=len(tr), validation_curves=len(val), skipped=int((~usable).sum()))
    model = Model(weights, power, scale_size, info)
    # Held-out samples first enter here, after freezing the selected network.
    c = model.coefficients(data.params, data.tc, data.tmin, scale=data.scale)
    err = errors(data, c, power=power)
    for j, name in enumerate(("train", "validation", "test")):
        if np.any(split == j):
            info[name] = summarize(err[split == j])
    return model
