"""OS-like Z2 singlet with external PhaseTracer xSM_OSlike bounds."""
import numpy as np

from .Action import ExternalAction


class SSM_OS(ExternalAction):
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
