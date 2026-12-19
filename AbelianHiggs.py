"""Radiatively induced transition of a charge-one Abelian Higgs field.

Use the dimensionally reduced theory of arXiv:2112.08912, Eqs. (3.22)–(3.24)
and Appendix A. The network approximates two integrals on the LO bounce.
"""
from functools import cached_property

import numpy as np
from numpy import pi
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .Action import ActionCurve, _weights

_LOOP = 1/(4*pi)**2
_LB = 2*(np.euler_gamma - np.log(4*pi))
_C = -0.34872273635229  # Eq. (A.18)
_QMIN, _QMAX = .15, .95


def _running(t, g2, lam):
    """One-loop solution of (A.7)–(A.9) at t = T/M, with mu^2(M) = -M^2/2."""
    tau = -1.5*np.log1p(-2/3*_LOOP*g2*np.log(t))
    b = g2*np.exp(2*tau/3)
    # The equation for lambda/g^2 is a Riccati equation with constant coefficients.
    center = 19/60
    width = np.sqrt(.3-center**2)
    theta0 = np.arctan((lam/g2-center)/width)
    theta = theta0 + 20*width*tau
    quartic = b*(center + width*np.tan(theta))
    mass = -.5/t**2*np.exp((8*center-6)*tau)*(np.cos(theta0)/np.cos(theta))**.4
    return b, quartic, mass


def _critical(p, h):
    """LO degeneracy, after eliminating the quadratic term between V = V' = 0."""
    k = h**1.5
    x = (2+k)/(6*pi*p)
    for _ in range(5):
        s = np.hypot(1, x)
        f = (s+2)/(s+1)**2
        slope = 6*pi*p - k*(f - (x*x/s)*(s+3)/(s+1)**3)
        x -= (6*pi*p*x - 2 - k*x*f)/slope
    ac = (2*x + k*x*x/(np.hypot(1, x)+1))/(4*pi) - p*x*x
    return ac, x


def _eft(t, g2, lam):
    """Match at Lambda = T. All dimensionful 3D parameters are in units of T."""
    b, l4, u = _running(t, g2, lam)
    loop, lb = _LOOP, _LB
    # G, H, L, K are g3^2, h3, lambda3, kappa3 divided by T, D = m_D^2/T^2.
    G = b*(1-lb*loop*b/3)
    H = b + loop*(4*b*b/3 + 8*b*l4 - lb*b*b/3)
    L = l4 + loop*(2*b*b + lb*(-10*l4*l4 - 3*b*b + 6*b*l4))
    K = loop*2*b*b/3
    D = b/3 + loop*(4*u*b + 4*b*l4/3 + 7*b*b/9 - lb*b*b/9)
    X = np.sqrt(D/H)
    h = H/G
    p = L*X/G**1.5
    ac, xc = _critical(p, h)
    # Fix Lambda_3/T by setting V_NLO(xc)-V_NLO(0)=0 at LO degeneracy
    # for each set of matched couplings (Sec. 3.4). Here x = phi3 sqrt(h3)/m_D.
    c1 = np.log(4*G*X**2)-1 + .5*h*h*(np.log(4*H*X**2)-1) + .75*K*H/G**2
    log_scale = (c1 + 2*np.log(xc) + .5*h*h*np.log1p(xc*xc))/(2+h*h)
    mass = (u + l4/3 + b/4
            + loop*(u*lb*(3*b-4*l4) - 2*b*b/9 + 2*b*l4/3
                    + lb*(-13*b*b/12 - 10*l4*l4/3 + 2*b*l4)
                    + (_C+np.log(3)-log_scale)*(-8*L*L-4*G*G-2*H*H+8*G*L)))
    a = mass/(G**1.5*X) - h**1.5/(4*pi)
    return a/ac, p, h, a, X/np.sqrt(G), xc, G


def _predict(q, p, h, a, ratio):
    """Recover B0 and the signed B1 including both the potential and Z_NLO."""
    if not np.all((p >= .030) & (p <= .075) & (h >= 1.0004) & (h <= 1.0016)
                  & (q >= _QMIN-1e-10) & (q <= _QMAX+1e-10)):
        raise ValueError("Reduced parameters outside the AbelianHiggs training range")
    inputs = np.stack([np.log(p/.0475)/.46, (q-.55)/.4, np.log((1-q)/.25)/1.5,
                       (h-1.001)/.0006], axis=-1)
    w = _weights("AbelianHiggs")
    hidden = np.tanh(inputs @ w["W"] + w["bias"])
    lo, nlo = np.exp(hidden @ w["output"] + w["offset"]).T
    prefactor = np.sqrt(a*ratio)/(1-q)**2
    return prefactor*ratio*a*lo, -prefactor*nlo


def _gap(p, h, a, ratio, xc, G):
    """Pressure difference in units of T^4 at the LO extrema through NLO."""
    x = xc.copy()
    k = h**1.5
    for _ in range(8):
        s = np.hypot(1, x)
        x -= ((a + p*x*x - (2*x + k*x*x/(s+1))/(4*pi))
              / (2*p*x - (2+k*x/s)/(4*pi)))
    s = np.hypot(1, x)
    v0 = a*x*x/2 + p*x**4/4 - (2*x**3 + k*(x*x/(s+1))**2*(s+.5))/(12*pi)
    v1 = _LOOP*x*x*(2*np.log(x/xc) + .5*h*h*np.log((1+x*x)/(1+xc*xc)))
    return -G**3*ratio**2*(ratio*v0 + v1)


class AbelianHiggs(ActionCurve):
    """Charge-one scalar with M in GeV and g^2, lambda defined at scale M.

    B0 and B1 are available over component_bounds. S3/T and the thermal
    history use the positive branch starting at B0+B1 = 1 (action_bounds).
    """
    parameters = ("M", "g2", "lam")

    def __init__(self, M, g2, lam, **cosmology):
        self.M, self.g2, self.lam = map(float, (M, g2, lam))
        if not 0 < self.M < np.inf:
            raise ValueError("M must be finite and positive in GeV")
        if not (.07 <= self.g2 <= .14 and .0005 <= self.lam <= .0015):
            raise ValueError("AbelianHiggs requires 0.07 <= g2 <= 0.14 and 0.0005 <= lam <= 0.0015")
        # Keep energy densities and the cosmological rate integrals representable.
        if not np.finfo(float).tiny**.25 < self.M < np.finfo(float).max**.25/100:
            raise ValueError("Mass scale outside floating-point range")
        self.rho_vac = self.M**4/(16*self.lam)  # Tree-level zero-temperature gap
        self.Tmin, self.Tc = self._at_q(0.), self._at_q(1.)
        self.is_FOPT = True
        super().__init__(**cosmology)

    def _at_q(self, q):
        guess = 1/np.sqrt(self.g2/2 + 2*self.lam/3)
        return self.M*brentq(lambda t: _eft(t, self.g2, self.lam)[0]-q, .8*guess, 1.5*guess)

    @cached_property
    def component_bounds(self):
        return self._at_q(_QMIN), self._at_q(_QMAX)

    @cached_property
    def _curve(self):
        # A single batched inference supplies a differentiable curve for the rate integrals.
        lo, hi = self.component_bounds
        t = lo + (hi-lo)*(.5-.5*np.cos(np.linspace(0, pi, 257)))
        t[0], t[-1] = lo, hi
        q, p, h, a, ratio, xc, G = _eft(t/self.M, self.g2, self.lam)
        b0, b1 = _predict(q, p, h, a, ratio)
        gap = t**4*_gap(p, h, a, ratio, xc, G)
        return CubicSpline(t, np.column_stack((b0, b1, gap)), extrapolate=False)

    @cached_property
    def action_bounds(self):
        lo, hi = self.component_bounds

        def total(t):
            b0, b1, _ = self._curve(t)
            return b0 + b1

        if total(hi) < 350:
            raise ValueError("Insufficient high-temperature coverage for nucleation")
        return brentq(lambda t: total(t)-1, lo, hi, xtol=1e-14*self.M), hi

    def _temperature(self, T, *, components=False):
        lo, hi = self.component_bounds if components else self.action_bounds
        t = np.asarray(T, dtype=float)
        if not np.all((lo <= t) & (t <= hi)):
            raise ValueError(f"T must lie in [{lo}, {hi}] GeV for this AbelianHiggs curve")
        return t

    def B0(self, T):
        """Leading bounce exponent."""
        return self._curve(self._temperature(T, components=True))[..., 0]

    def B1(self, T):
        """Signed next-to-leading correction evaluated on the LO bounce."""
        return self._curve(self._temperature(T, components=True))[..., 1]

    def _evaluate(self, T, derivative=False):
        y = self._curve(self._temperature(T), int(derivative))
        return y[..., 0] + y[..., 1]

    def _free_energy(self, t):
        return self._curve(t)[..., 2], self._curve(t, 1)[..., 2]

    def _parameter_summary(self):
        lo, hi = self.action_bounds
        return f"{super()._parameter_summary()}  action range=[{lo:.9g}, {hi:.9g}] GeV"
