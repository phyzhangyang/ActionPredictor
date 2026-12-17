"""One-field thermal quartic with a metastable origin."""
import math
import numpy as np

from .Action import Action


class Quartic(Action):
    spinodal_power = 1.5
    include_tmin = True
    parameters = ("m2", "kappa", "lam", "c")

    def __init__(self, m2, kappa, lam, c, **cosmology):
        self.m2, self.kappa, self.lam, self.c = map(float, (m2,kappa,lam,c))
        if not all(math.isfinite(getattr(self,k)) for k in self.parameters):
            raise ValueError("Parameters must be finite")
        if min(self.m2,self.lam,self.c) <= 0 or self.kappa >= 0:
            raise ValueError("Quartic requires m2, lam, c > 0 and kappa < 0")
        self.is_FOPT = True
        self.Tmin = math.sqrt(self.m2/self.c)
        self.Tc = math.hypot(math.sqrt(self.m2), -.5*self.kappa/math.sqrt(self.lam))/math.sqrt(self.c)
        if not self.Tc > self.Tmin:
            raise ValueError("Unresolved metastability interval")
        self.rho_vac = float(self._free_energy(0.)[0])
        super().__init__(**cosmology)

    def potential(self, phi, T):
        phi, t = np.asarray(phi,dtype=float), np.asarray(T,dtype=float)
        return phi**2 * (self.c*t**2-self.m2 + phi*(self.kappa+self.lam*phi))

    def _free_energy(self, t):
        a = self.c*t**2-self.m2
        phi = (-3*self.kappa + np.sqrt(9*self.kappa**2-32*self.lam*a))/(8*self.lam)
        return -self.potential(phi,t), -2*self.c*t*phi**2

    def _features(self):
        r = self.Tmin/self.Tc
        return np.array([r,math.log(r),math.log1p(-r)]), -self.kappa/self.lam**1.5/self.Tc
