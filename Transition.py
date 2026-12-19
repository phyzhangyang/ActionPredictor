"""Thermal nucleation and bubble growth for adiabatic cooling with constant g*."""
from functools import cached_property
import math

import numpy as np
from scipy.integrate import cumulative_trapezoid

MPL_REDUCED = 2.435e18  # GeV


def _crossing(t, values, level):
    """First crossing on a descending temperature grid."""
    hits = np.flatnonzero(values >= level)
    if not len(hits):
        return None
    i = hits[0]
    if i == 0:
        return float(t[0])
    fraction = (level-values[i-1])/(values[i]-values[i-1])
    return float(t[i-1] + fraction*(t[i]-t[i-1]))


class Transition:
    has_alpha = True

    def __init__(self, *, vw=1., gstar=106.75, vacuum=True, pf_p=.70, pf_f=.01):
        self.vw, self.gstar, self.pf_p, self.pf_f = map(float,(vw,gstar,pf_p,pf_f))
        if not (0 < self.vw <= 1 and 0 < self.gstar < math.inf and 0 < self.pf_f < self.pf_p < 1):
            raise ValueError("Require 0 < vw <= 1, gstar > 0 and 0 < pf_f < pf_p < 1")
        if not isinstance(vacuum, bool):
            raise ValueError("vacuum must be a boolean")
        self.vacuum = vacuum
        self._ready = True

    def __setattr__(self, name, value):
        if getattr(self, "_ready", False):
            raise AttributeError("Create a new model to change parameters and reset cached observables")
        object.__setattr__(self, name, value)

    def _radiation(self, t):
        return np.pi**2/30*self.gstar*t**4

    def H(self, T):
        t = np.asarray(T,dtype=float)
        if not self.is_FOPT or not np.all(np.isfinite(t) & (t>0)):
            raise ValueError("H requires a valid transition and positive temperature")
        return np.sqrt((self._radiation(t)+(self.rho_vac if self.vacuum else 0.))/3)/MPL_REDUCED

    def alpha(self, T):
        if not self.has_alpha:
            raise ValueError(f"{type(self).__name__}.alpha requires a free-energy gap table supplied as delta_v")
        t = self._temperature(T)
        gap, derivative = self._free_energy(t)
        return (gap-t*derivative/4)/self._radiation(t)

    def beta_over_H(self, T):
        return np.asarray(T)*self.dS3_over_T(T)

    def beta(self, T):
        return self.H(T)*self.beta_over_H(T)

    @property
    def action_bounds(self):
        """Integration limits, which can be narrower than the metastability interval."""
        return self.Tmin, self.Tc

    @cached_property
    def _history(self):
        # Extra points near both endpoints resolve narrow nucleation windows
        # and the low-temperature tail of a singlet metastable down to zero.
        edge = np.geomspace(1e-8,.1,4096)
        u = np.unique(np.r_[edge,np.linspace(.1,.9,16385),1-edge])
        lo, hi = self.action_bounds
        t = np.unique(lo+(hi-lo)*u)[::-1]
        t = t[(t>lo)&(t<hi)]
        if len(t)<2:
            raise ValueError("Temperature interval below floating-point resolution")
        # Resolve the exponential rate even when B changes by order one
        # within a single grid cell. Include both sides of a possible minimum.
        b = self.S3_over_T(t)
        for _ in range(4):
            steps = np.ceil(np.abs(np.diff(np.minimum(b, 350.)))/.025).astype(int)
            cells = np.flatnonzero(steps > 1)
            if not len(cells):
                break
            count = np.minimum(steps[cells], 64)
            indices = np.repeat(cells, count-1)
            start = np.repeat(np.cumsum(count-1)-(count-1), count-1)
            fraction = (np.arange(len(indices))-start+1)/np.repeat(count,count-1)
            extra = t[indices] + fraction*(t[indices+1]-t[indices])
            t = np.unique(np.r_[t,extra])[::-1]
            b = self.S3_over_T(t)
        h = self.H(t)
        rate = np.exp(1.5*np.log(b/(2*np.pi))-b)  # Gamma / T^4
        return t, h, rate

    @cached_property
    def TN(self):
        if not self.is_FOPT:
            return None
        t, h, rate = self._history
        count = cumulative_trapezoid(rate*(t/h)**4/t, -t, initial=0.)
        return _crossing(t,count,1.)

    @cached_property
    def _growth(self):
        # M_j = integral Gamma/(T'^4 H') R^j dT', R = integral_T^T' vw/H dT.
        # Recursion dM_j/d(-T) = j vw M_(j-1)/H avoids a nested integral.
        t, h, rate = self._history
        moment = cumulative_trapezoid(rate/h, -t, initial=0.)
        for j in (1,2,3):
            slope = j*self.vw*moment/h
            moment = cumulative_trapezoid(slope, -t, initial=0.)
        return 4*np.pi/3*moment, 4*np.pi/3*t*slope

    def false_vacuum_fraction(self, T):
        temp = self._temperature(T)
        t = self._history[0]
        if np.any(temp<t[-1]):
            raise ValueError("Below the integrated temperature range")
        return np.exp(-np.interp(-temp,-t,self._growth[0]))

    @cached_property
    def TP(self):
        if not self.is_FOPT:
            return None
        return _crossing(self._history[0],self._growth[0],-math.log(self.pf_p))

    @cached_property
    def TF(self):
        if not self.is_FOPT:
            return None
        return _crossing(self._history[0],self._growth[0],-math.log(self.pf_f))

    def shrinking(self, T):
        """True when d(a^3 P_false)/dt < 0."""
        self.false_vacuum_fraction(T)
        return np.interp(-np.asarray(T),-self._history[0],self._growth[1]) > 3

    @property
    def completed(self):
        return self.TF is not None and bool(self.shrinking(self.TF))

    def _parameter_summary(self):
        return " ".join(f"{key}={getattr(self,key):g}" for key in self.parameters)

    def summary(self):
        print("ActionPredictor", type(self).__name__)
        print(self._parameter_summary())
        print("First-order transition:", self.is_FOPT)
        if not self.is_FOPT:
            return
        print(f"vw={self.vw:g}  gstar={self.gstar:g}  vacuum={self.vacuum}")
        print(f"Tc={self.Tc:.9g} GeV  Tmin={self.Tmin:.9g} GeV")
        print("       T [GeV]      beta/H      beta [GeV]       alpha    shrinking")
        for name in ("TN","TP","TF"):
            t = getattr(self,name)
            if t is None:
                print(f"{name:5} no crossing in integrated range")
            else:
                alpha = f"{self.alpha(t):11.6g}" if self.has_alpha else f"{'n/a':>11}"
                print(f"{name:5} {t:10.7g} {self.beta_over_H(t):11.6g} {self.beta(t):15.6g}"
                      f" {alpha}    {self.shrinking(t)}")
        print("Completion criterion met:",self.completed)
