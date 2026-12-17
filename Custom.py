"""Use a trained network for one externally identified transition."""
import numpy as np

from .Action import ExternalAction
from .Train import Model


class Custom(ExternalAction):
    """Accept a saved network path or a Model instance and one parameter vector.

    Supply Tc and Tmin in GeV for the same transition. For a network trained
    with external features or coefficient factors, use the same conventions.
    """

    def __init__(self, model, params, Tc=None, Tmin=None, *, scale=None,
                 rho_vac=None, delta_v=None, vacuum=None, **cosmology):
        if Tc is None or Tmin is None:
            raise ValueError("Custom requires both Tc and Tmin in GeV")
        self.Tc, self.Tmin = float(Tc), float(Tmin)
        p = np.asarray(params, float)
        if p.ndim != 1:
            raise ValueError("Custom requires a single parameter vector")
        self.params = tuple(map(float, p))
        network = model if isinstance(model, Model) else Model.load(model)
        self.spinodal_power = network.power
        c = network.coefficients(p, self.Tc, self.Tmin, scale=scale)
        self.coefficients = tuple(map(float, c))
        super().__init__(rho_vac=rho_vac, delta_v=delta_v, vacuum=vacuum, **cosmology)

    def _parameter_summary(self):
        return f"params={self.params}"
