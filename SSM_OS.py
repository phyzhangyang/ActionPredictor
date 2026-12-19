"""OS-like Z2 singlet with external PhaseTracer xSM_OSlike bounds."""
from functools import cached_property

import numpy as np
from scipy.special import expit

from .Action import ExternalAction, _bernstein_terms, _weights


def _mlp(h, weights, dh=None):
    """Apply the two SiLU layers, optionally propagating d/du."""
    for i in (1, 2):
        w = weights[f"w{i}"].T
        s = expit(h)
        h = h*s
        if dh is not None:
            dh = (dh*(s + h*(1-s))) @ w
        h = h @ w + weights[f"b{i}"]
    return h.astype(float), dh


class SSM_OS(ExternalAction):
    """The (0,w) -> (v_h,0) transition identified externally with PhaseTracer.

    Tc and Tmin are the unshifted bounds in GeV. Optional rho_vac and
    delta_v supply the zero-temperature gap and a table of (T, V_false-V_true).
    The default Bernstein and experimental Plus6 networks predict a curve.
    The experimental pointwise network also takes the query temperature.
    """
    parameters = ("ms", "ls", "lhs")
    methods = ("bernstein", "plus6", "pointwise")

    def __init__(self, ms, ls, lhs, Tc=None, Tmin=None, *, rho_vac=None, delta_v=None,
                 vacuum=None, method="bernstein", **cosmology):
        self.Tc, self.Tmin = self._bounds(Tc, Tmin)
        self.ms, self.ls, self.lhs = self._parameters(ms, ls, lhs)
        if method not in self.methods:
            raise ValueError(f"SSM_OS method must be one of {self.methods}")
        self.method = method
        super().__init__(rho_vac=rho_vac, delta_v=delta_v, vacuum=vacuum, **cosmology)

    @staticmethod
    def _bounds(Tc, Tmin):
        if Tc is None or Tmin is None:
            raise ValueError("SSM_OS requires both Tc and Tmin in GeV from PhaseTracer's xSM_OSlike model (Parwani).")
        try:
            tc, tm = float(Tc), float(Tmin)
        except (TypeError, ValueError) as exc:
            raise ValueError("SSM_OS requires numeric Tc and Tmin in GeV") from exc
        if not (0 <= tm < tc < np.inf and tc - tm >= 2.):
            raise ValueError("SSM_OS requires finite Tc and Tmin with Tmin >= 0 and Tc - Tmin >= 2 GeV")
        return tc, tm

    @staticmethod
    def _parameters(ms, ls, lhs):
        ms, ls, lhs = map(float, (ms, ls, lhs))
        if not (10 <= ms <= 120 and .01 <= ls <= .2 and .15 <= lhs <= .6):
            raise ValueError("SSM_OS requires ms in [10,120], ls in [.01,.2], lhs in [.15,.6]")
        return ms, ls, lhs

    def _features(self):
        # The tree-level ratios condition the regression only. Bounds are external.
        v = 247.4544243292407
        lh = 125.25**2/(2*v**2)
        r = self.Tmin/self.Tc
        width = (self.Tc-self.Tmin)/self.Tc
        depth = (.5*self.lhs-(self.ms/v)**2)/np.sqrt(self.ls*lh)
        portal = self.lhs/(2*np.sqrt(lh*self.ls))
        inputs = np.array([np.log(self.ms/v), np.log(self.ls), np.log(self.lhs),
                           np.log(self.Tc/v), self.Tmin/v, np.log(width), r, np.sqrt(r),
                           self.Tmin == 0, depth, portal, np.arcsinh(20*(portal-1)),
                           np.arcsinh(20*(1-depth)), (self.Tc/v)**2, depth*portal])
        return inputs, 1.

    @cached_property
    def _projection(self):
        # Only the last four inputs of the pointwise MLP vary with temperature.
        w = _weights("SSM_OS_" + self.method)
        x = (self._features()[0] - w["mean"]) / w["std"]
        h = x.astype(np.float32) @ w["w0"][:, :x.size].T + w["b0"]
        return w, h

    @cached_property
    def coefficients(self):
        """Bernstein coefficients, or (log coefficients, power) for Plus6."""
        if self.method == "bernstein":
            return super().coefficients
        if self.method == "pointwise":
            raise AttributeError("The pointwise network has no curve coefficients")
        w, h = self._projection
        out, _ = _mlp(h, w)
        power = float(np.logaddexp(0., out[7])) if self.Tmin > 0 else 0.
        return tuple(out[:7] + w["bias"]), power

    def _evaluate(self, T, derivative=False):
        if self.method == "bernstein":
            return super()._evaluate(T, derivative)
        t = self._temperature(T)
        width = self.Tc - self.Tmin
        u, v = (t-self.Tmin)/width, (self.Tc-t)/width
        # y is log[(S3/T) (T/Tc) (1-u)^2]. Its derivative is taken in u.
        if self.method == "plus6":
            c, power = self.coefficients
            y = _bernstein_terms(u, v) @ c + power*np.log(u)
            if derivative:
                dy = _bernstein_terms(u, v, degree=5) @ (6*np.diff(c)) + power/u
        else:
            w, h = self._projection
            matrix = w["w0"][:, -4:].T
            features = np.stack([u, np.log(u), np.log(v), np.log(t/self.Tc)], axis=-1)
            z = ((features - w["mt"]) / w["st"]).astype(matrix.dtype)
            dh = None
            if derivative:
                df = np.stack([np.ones_like(u), 1/u, -1/v, width/t], axis=-1)
                dh = (df / w["st"]) @ matrix
            out, dout = _mlp(z @ matrix + h, w, dh)
            y = out[..., 0] + w["bias"]
            if derivative:
                dy = dout[..., 0]
        b = np.exp(y)*self.Tc/t/v**2
        return b*((dy + 2/v)/width - 1/t) if derivative else b

    def _parameter_summary(self):
        text = super()._parameter_summary()
        return text if self.method == "bernstein" else f"{text}  method={self.method}"
