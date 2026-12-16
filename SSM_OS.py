"""OS-like Z2 singlet using PhaseTracer xSM_OSlike, Landau gauge and Parwani."""
from pathlib import Path
import subprocess

import numpy as np
from scipy.interpolate import CubicSpline

from .Action import Action


class SSM_OS(Action):
    """The (0,w) -> (v_h,0) transition identified externally with PhaseTracer.

    Tc and Tmin are the unshifted bounds in GeV. Optional rho_vac and
    delta_v supply the zero-temperature gap and a table of (T, V_false-V_true).
    Only the five model and temperature inputs enter the network.
    """
    parameters = ("ms", "ls", "lhs")

    def __init__(self, ms, ls, lhs, Tc=None, Tmin=None, *, rho_vac=None, delta_v=None,
                 vacuum=None, **cosmology):
        self.Tc, self.Tmin = self._bounds(Tc, Tmin)
        self.ms, self.ls, self.lhs = self._parameters(ms, ls, lhs)
        self.is_FOPT = True  # The supplied bounds certify the selected channel.
        self.rho_vac = None if rho_vac is None else float(rho_vac)
        if vacuum is None:
            vacuum = self.rho_vac is not None
        if vacuum and (self.rho_vac is None or not 0 <= self.rho_vac < np.inf):
            raise ValueError("Vacuum expansion requires a finite, nonnegative OS rho_vac in GeV^4")
        self.has_alpha = delta_v is not None
        if self.has_alpha:
            table = np.asarray(delta_v, dtype=float)
            if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 4
                    or not np.isfinite(table).all() or not np.all(np.diff(table[:,0]) > 0)
                    or table[0,0] > self.Tmin or table[-1,0] < self.Tc):
                raise ValueError("delta_v needs at least four ordered (T, gap) rows covering [Tmin, Tc]")
            self._gap = CubicSpline(table[:,0], table[:,1], extrapolate=False)
        super().__init__(vacuum=vacuum, **cosmology)

    @staticmethod
    def _bounds(Tc, Tmin):
        if Tc is None or Tmin is None:
            raise ValueError("SSM_OS requires both Tc and Tmin in GeV. Compute them with PhaseTracer first.")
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

    @classmethod
    def from_phasetracer(cls, ms, ls, lhs, executable, *, Tc=None, Tmin=None, **cosmology):
        """Check the required bounds and load thermodynamics for the same transition."""
        tc, tm = cls._bounds(Tc, Tmin)
        params = cls._parameters(ms, ls, lhs)
        try:
            result = subprocess.run([str(Path(executable).expanduser().resolve()), *map(str, params)],
                                    check=True, capture_output=True, text=True, timeout=90)
        except subprocess.CalledProcessError as exc:
            raise ValueError(exc.stderr.strip() or "PhaseTracer failed") from exc
        except subprocess.TimeoutExpired as exc:
            raise ValueError("PhaseTracer exceeded the 90 second time limit") from exc

        rows = [line.split() for line in result.stdout.splitlines() if line.strip()]
        bounds = [r[1:] for r in rows if r[0] == "bounds"]
        rho = [r[1:] for r in rows if r[0] == "rho_vac"]
        gap = [r[1:] for r in rows if r[0] == "gap"]
        if len(bounds) != 1 or len(bounds[0]) != 2:
            raise ValueError("Expected one 'bounds Tc Tmin' line from phase_endpoints")
        traced = cls._bounds(*bounds[0])
        if not np.allclose([tc, tm], traced, rtol=0, atol=1e-6):
            raise ValueError("Tc and Tmin must match the PhaseTracer transition within 1e-6 GeV")
        if rho and (len(rho) != 1 or len(rho[0]) != 1):
            raise ValueError("Invalid rho_vac from phase_endpoints")
        if rho:
            cosmology.setdefault("rho_vac", float(rho[0][0]))
        if gap:
            cosmology.setdefault("delta_v", gap)
        # Keep the full precision of the verified bounds for the gap spline.
        return cls(*params, *traced, **cosmology)

    def _free_energy(self, t):
        return self._gap(t), self._gap(t, 1)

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
