"""Shared neural inference and analytic Bernstein derivatives."""
from functools import cached_property, lru_cache
from pathlib import Path
from math import comb

import numpy as np

from .Transition import Transition


@lru_cache(maxsize=3)
def _weights(name):
    path = Path(__file__).parent / "weights" / (name + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _bernstein(coefficients, u, v):
    degree = len(coefficients) - 1
    k = np.arange(degree + 1)
    factors = np.array([comb(degree, i) for i in k]) * coefficients
    return (factors * u[..., None]**k * v[..., None]**(degree-k)).sum(axis=-1)


class Action(Transition):
    spinodal_power = 0

    @cached_property
    def coefficients(self):
        if not self.is_FOPT:
            raise ValueError("No first-order transition on the selected branch")
        inputs, scale = self._features()
        weights = _weights(type(self).__name__)
        x = ((inputs - weights["mean"]) / weights["std"]).astype(np.float32)
        for i in range(3):
            x = np.einsum("ij,j->i", weights[f"w{i}"], x) + weights[f"b{i}"]
            if i < 2:
                e = np.exp(-np.abs(x))
                x = x * np.where(x >= 0, 1/(1+e), e/(1+e))
        result = np.exp(x.astype(float) + weights.get("bias", 0.)) * scale
        if not np.all(np.isfinite(result) & (result > 0)):
            raise ValueError("Invalid coefficients outside the model's reliable domain")
        return tuple(map(float, result))

    def _temperature(self, T):
        if not self.is_FOPT:
            raise ValueError("No first-order transition on the selected branch")
        t = np.asarray(T, dtype=float)
        lower = t >= self.Tmin if self.spinodal_power else t > self.Tmin
        if not np.all(np.isfinite(t) & lower & (t < self.Tc)):
            left = "[" if self.spinodal_power else "("
            raise ValueError(f"T must lie in {left}{self.Tmin}, {self.Tc}) GeV")
        return t

    def _evaluate(self, T, derivative=False):
        t = self._temperature(T)
        width = self.Tc - self.Tmin
        u, v = (t-self.Tmin)/width, (self.Tc-t)/width
        p = _bernstein(self.coefficients, u, v)
        shape = u**self.spinodal_power
        prefactor = self.Tc / t / v**2
        if not derivative:
            return prefactor * shape * p
        dp = _bernstein(6*np.diff(self.coefficients), u, v)
        dshape = self.spinodal_power * np.sqrt(u) if self.spinodal_power else 0.
        return prefactor * ((shape*dp + dshape*p)/width
                            + shape*p*(2/(self.Tc-t) - 1/t))

    def S3_over_T(self, T):
        return self._evaluate(T)

    def S3(self, T):
        return np.asarray(T) * self.S3_over_T(T)

    def dS3_over_T(self, T):
        """Derivative of S3/T with respect to temperature, in GeV^-1."""
        return self._evaluate(T, derivative=True)

    def _grid(self, points):
        if not self.is_FOPT or points < 2:
            raise ValueError("A transition and at least two points are required")
        return self.Tmin + (self.Tc-self.Tmin)*np.linspace(.001, .999, points)

    def save(self, filename="action.dat", points=1000):
        t = self._grid(points)
        b = self.S3_over_T(t)
        np.savetxt(filename, np.column_stack((t,t*b,b,self.beta_over_H(t))),
                   header="T_GeV S3_GeV S3_over_T beta_over_H")

    def plot(self, filename=None, points=1000):
        t = self._grid(points)
        if filename is None:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(layout="constrained")
        else:
            from matplotlib.figure import Figure
            fig = Figure(layout="constrained")
            ax = fig.subplots()
        ax.semilogy(t, self.S3_over_T(t), color="#155d75")
        for label, color in zip(("TN","TP","TF"), ("#ba5128","#008364","#8959a5")):
            temp = getattr(self, label)
            if temp is not None:
                ax.axvline(temp, color=color, ls="--", label=f"{label} = {temp:.4g} GeV")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        ax.set(xlabel="T [GeV]", ylabel=r"$S_3/T$", title=type(self).__name__)
        if filename is None:
            plt.show()
        else:
            fig.savefig(filename, dpi=180)
        return ax
