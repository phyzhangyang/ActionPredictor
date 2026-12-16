"""Z2 singlet-to-Higgs transition in the PhaseTracer high-temperature convention."""
import math
import numpy as np

from .Action import Action

V = 247.4544243292407
AH = 125.25**2/2
LH = AH/V**2
G, GP, YT = .6477096097526751, .3585644903737741, .9341361105006658
CH_SM = (9*G**2 + 3*GP**2 + 12*YT**2 + 24*LH)/48


class SSM_HT(Action):
    parameters = ("ms", "ls", "lhs")

    def __init__(self, ms, ls, lhs, **cosmology):
        ms, ls, lhs = map(float,(ms,ls,lhs))
        self.ms, self.ls, self.lhs = ms, ls, lhs
        if not all(map(math.isfinite,(ms,ls,lhs))) or min(ms,ls,lhs) <= 0:
            raise ValueError("ms, ls and lhs must be finite and positive")
        self.a_s = lhs*V**2/2 - ms**2
        self.ch, self.cs = CH_SM + lhs/24, ls/4 + lhs/6
        self.r = math.sqrt(LH/ls)
        self.Tc = self.Tmin = None
        self.is_FOPT = self._phase()
        self.rho_vac = (AH**2/LH - self.a_s**2/ls)/4 if self.is_FOPT else None
        super().__init__(**cosmology)

    def _phase(self):
        # Electroweak ground state, tree-level barrier, singlet breaking first.
        num = AH-self.r*self.a_s
        den = self.ch-self.r*self.cs
        gap = self.ch*self.a_s-self.cs*AH
        if self.lhs <= 2*math.sqrt(LH*self.ls) or min(num,den,gap,self.a_s) <= 0:
            return False
        tc = math.sqrt(num/den)
        n = AH-self.lhs*self.a_s/(2*self.ls)
        d = self.ch-self.lhs*self.cs/(2*self.ls)
        if n > 0 and d <= 0:
            return False
        tm = math.sqrt(n/d) if n > 0 else 0.
        if tm >= tc:
            return False
        self.Tc, self.Tmin = tc, tm
        self.hc = math.sqrt(self.r*gap/den/LH)
        return True

    def potential(self, h, s, T):
        h, s, t = (np.asarray(x,dtype=float) for x in (h,s,T))
        return ((self.ch*t*t-AH)*h*h/2 + (self.cs*t*t-self.a_s)*s*s/2
                + (LH*h**4+self.ls*s**4+self.lhs*h*h*s*s)/4)

    def _free_energy(self, t):
        ah, a_s = AH-self.ch*t**2, self.a_s-self.cs*t**2
        return (ah**2/LH-a_s**2/self.ls)/4, t*(self.cs*a_s/self.ls-self.ch*ah/LH)

    def _features(self):
        if not (10 <= self.ms <= 120 and .01 <= self.ls <= .2 and .15 <= self.lhs <= .6):
            raise ValueError("Action network requires ms in [10,120], ls in [.01,.2], lhs in [.15,.6]")
        tc, tm = self.Tc, self.Tmin
        ahc = LH*self.hc**2
        asc = ahc*math.sqrt(self.ls/LH)
        excess = self.lhs/(2*math.sqrt(LH*self.ls))-1
        mass0 = self.lhs*self.a_s/(2*self.ls)-AH
        ratio = max(0.,mass0/(excess*ahc))
        inputs = np.array([math.log(self.ls/LH), math.log(excess),
                           math.log1p(self.ch*tc**2/ahc), math.log1p(self.cs*tc**2/asc),
                           math.log((tc-tm)/tc), tm/tc, -mass0/AH, math.log(ratio+.0001)])
        slope = (self.ch-self.r*self.cs)*tc**2/ahc
        scale = self.hc/(math.sqrt(LH)*tc)*(excess/(1+excess))**1.5/(slope*((tc-tm)/tc))**2
        u = np.linspace(0.,1.,7)
        u[0] = .004
        curvature = u*(2*tm+u*(tc-tm))/(tc+tm) if tm>0 else u*u+(1-u*u)*ratio
        return inputs, scale*np.sqrt(curvature)
