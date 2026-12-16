# ActionPredictor

ActionPredictor predicts the thermal bounce action $S_3(T)$ and the ratio $B(T)=S_3(T)/T$ for a one-field quartic potential and a two-field, high-temperature singlet model. For each parameter point, it computes the temperature interval analytically. A single neural network evaluation then gives seven positive coefficients for a degree-six Bernstein polynomial that describes the action curve.

The package uses analytic derivatives to compute the transition strength and inverse duration. It integrates the nucleation rate and bubble growth to determine the nucleation, percolation, and completion temperatures.

## Citation

If you use ActionPredictor in your research, please cite the paper that introduced the action-curve fitting and neural prediction method.

Ligong Bian, Hongxin Wang, Yang Xiao, Ji-Chong Yang, Jin Min Yang, and Yang Zhang, *Enhancing phase transition calculations with fitting and neural network*, **JHEP 08 (2026) 046**. [Journal article](https://doi.org/10.1007/JHEP08%282026%29046) · [arXiv:2510.10667](https://arxiv.org/abs/2510.10667)

<details>
<summary>BibTeX</summary>

```bibtex
@article{Bian:2026ActionPredictor,
  author        = {Bian, Ligong and Wang, Hongxin and Xiao, Yang and Yang, Ji-Chong and Yang, Jin Min and Zhang, Yang},
  title         = {Enhancing phase transition calculations with fitting and neural network},
  journal       = {JHEP},
  volume        = {08},
  pages         = {046},
  year          = {2026},
  doi           = {10.1007/JHEP08(2026)046},
  eprint        = {2510.10667},
  archivePrefix = {arXiv},
  primaryClass  = {hep-ph}
}
```

</details>

## Method improvements and prediction accuracy

ActionPredictor improves on the neural prediction method introduced in the paper. Both models determine $T_c$ and $T_{\min}$ analytically from the potential. This removes errors from learned temperature bounds, which can shift the pole near $T_c$. Each model uses one neural network to predict seven positive Bernstein coefficients. Training minimizes the error in the reconstructed $\log(S_3/T)$ at numerical bounce temperatures.

With $u=(T-T_{\min})/(T_c-T_{\min})$, the prediction takes the form

$$
B(T)=\frac{T_c}{T}\frac{F(u)}{(1-u)^2}
\sum_{k=0}^{6} b_k \binom{6}{k}u^k(1-u)^{6-k}.
$$

The quartic model uses $F(u)=u^{3/2}$ to capture the vanishing action at the lower stability limit. The singlet model uses $F(u)=1$ and scales its coefficients using the curvature at the false vacuum.

**The current pretrained models achieved median relative curve errors of 0.205% for the quartic potential and 0.689% for the high-temperature singlet model.** The table reports new benchmarks of the improved software on held-out parameter points. The paper describes the original method.

| Model | Curves passing / evaluated | Pass rate | Median error | 90th percentile error |
| --- | ---: | ---: | ---: | ---: |
| One-field quartic | 1,578 / 1,578 | 100% | 0.205% | 0.448% |
| Two-field high-temperature singlet | 149 / 149 | 100% | 0.689% | 1.575% |

Each curve counts once. A prediction passes if it covers every retained reference temperature in the window $1\le B\le1000$ and its relative error satisfies

$$
\epsilon=\left[\frac{\int (B_{\rm pred}-B_{\rm ref})^2\,dT}
{\int B_{\rm ref}^2\,dT}\right]^{1/2}\le 0.10.
$$

We use trapezoidal integration on the reference temperature grid. The quartic benchmark covers 59,250 numerical bounce values. Of 256 held-out singlet parameter points, 149 had at least four valid reference temperatures in the evaluation window. These 149 curves contributed 1,653 values. The other 107 curves had too few in-window points to score.

A separate check against higher-resolution two-field bounce solutions at 129 off-grid temperatures in the same window gave a median pointwise relative error of **0.80%** and a 90th percentile of **3.27%**. The accuracy figures apply to $S_3/T$. Derived quantities such as $T_N$, $T_P$, $T_F$, and $\beta/H$ require separate validation.

## Quick start

ActionPredictor requires Python 3.9 or later, NumPy, and SciPy. Matplotlib is optional for plotting. Both pretrained models are included and run offline.

Run the commands below from the **parent directory** of the `ActionPredictor` folder, or add that parent directory to `PYTHONPATH`. If you downloaded a GitHub source archive, rename the extracted folder to `ActionPredictor` first.

```sh
python -m pip install numpy scipy matplotlib
python -m ActionPredictor Quartic 100 -10 0.1 0.1
python -m ActionPredictor SSM_HT 65 0.1 0.3
python -m ActionPredictor SSM_HT 65 0.1 0.3 -T 55 60
python -m ActionPredictor SSM_HT 65 0.1 0.3 --vw 0.6 --save action.dat --plot curve.png
python -m ActionPredictor SSM_HT 65 0.1 0.3 --no-vacuum
```

By default, the command prints a transition summary. Use `-T` to query individual temperatures. Use `--plot` alone to display the curve or supply a filename to save it.

## Python API

```python
from ActionPredictor import Quartic, SSM_HT

q = Quartic(m2=100, kappa=-10, lam=0.1, c=0.1)
m = SSM_HT(ms=65, ls=0.1, lhs=0.3, vacuum=True, vw=1.0)

print(q.S3_over_T(50))  # 11.569584
print(m.is_FOPT, m.Tc, m.Tmin)
print(m.S3_over_T([55, 60]), m.S3(60), m.dS3_over_T(60))
print(m.coefficients)
print(m.T140, m.TN, m.TP, m.TF, m.completed)

if m.TP is not None:
    print(m.beta_over_H(m.TP), m.beta(m.TP), m.alpha(m.TP))
    print(m.H(m.TP), m.false_vacuum_fraction(m.TP), m.shrinking(m.TP))

m.summary()
m.save("action.dat")
m.plot("curve.png")
```

Temperatures, fields, $S_3$, $H$, and $\beta$ are in GeV. Potential energy densities are in GeV$^4$. The method `dS3_over_T(T)` returns $d(S_3/T)/dT$ in inverse GeV. The four columns written by `save` are $T$, $S_3$, $S_3/T$, and $\beta/H$.

Each model caches the coefficients and integrals on first use. Create a new instance to change the parameters.

## Models and analytic temperature bounds

### One-field quartic potential

`Quartic(m2, kappa, lam, c)` describes thermal decay from the origin. The argument `m2` is the squared mass in GeV². The model requires $m^2,\lambda,c>0$ and $\kappa<0$. Use `q.potential(phi, T)` to evaluate the potential.

$$
V(\phi,T)=(cT^2-m^2)\phi^2+\kappa\phi^3+\lambda\phi^4.
$$

The origin loses stability at $T_{\min}$, and the two phases are degenerate at $T_c$.

$$
T_{\min}^2=\frac{m^2}{c},\qquad
T_c^2=\frac{m^2+\kappa^2/(4\lambda)}{c}.
$$

The action is defined for $T_{\min}\le T<T_c$. The approximate marginal ranges of the training scan are listed below. Predictions outside these ranges involve extrapolation.

| Argument | Training range |
| --- | --- |
| `m2` | 0.01617 to 200 GeV² |
| `kappa` | −30 to −0.457 GeV |
| `lam` | 0.001187 to 2 |
| `c` | 0.002919 to 2 |

### High-temperature real singlet model

`SSM_HT(ms, ls, lhs)` describes the first-order transition $(0,w)\to(v_h,0)$ in the $Z_2$-symmetric singlet model. Use `m.potential(h, s, T)` to evaluate the potential.

| Argument | Meaning | Network range |
| --- | --- | --- |
| `ms` | Singlet mass in the electroweak vacuum | 10 to 120 GeV |
| `ls` | Singlet quartic coupling $\lambda_s$ | 0.01 to 0.20 |
| `lhs` | Higgs–singlet portal coupling $\lambda_{hs}$ | 0.15 to 0.60 |

$$
V(h,s,T)=-\frac{A_h h^2+A_s s^2}{2}
+\frac{\lambda_h h^4+\lambda_s s^4+\lambda_{hs}h^2s^2}{4}.
$$

Here $A_i=a_i-c_iT^2$, $a_h=m_h^2/2$, $\lambda_h=a_h/v^2$, and $a_s=\lambda_{hs}v^2/2-m_s^2$. The thermal mass coefficients and Standard Model inputs are given in [SSM_HT.py](SSM_HT.py).

With $r=\sqrt{\lambda_h/\lambda_s}$, the model checks the following conditions analytically.

$$
a_s>0,\quad a_h>r a_s,\quad c_h>r c_s,\quad
c_h a_s>c_s a_h,\quad \lambda_{hs}>2\sqrt{\lambda_h\lambda_s}.
$$

The critical temperature follows from equality of the two free energies. The lower bound follows from the Higgs curvature at the singlet minimum. Define $n=a_h-\lambda_{hs}a_s/(2\lambda_s)$.

$$
T_c^2=\frac{a_h-r a_s}{c_h-r c_s},\qquad
T_{\min}^2=\begin{cases}
n/(c_h-\lambda_{hs}c_s/(2\lambda_s)) & n>0,\\
0 & n\le 0.
\end{cases}
$$

The action is defined for $T_{\min}<T<T_c$. The flag `is_FOPT` indicates whether this first-order transition channel exists. If it is absent, the temperature bounds and transition temperatures are `None`. The separate flag `completed` tests whether the transition reaches the completion criterion.

## Cosmology and observables

| Python argument | Default | CLI option | Meaning |
| --- | ---: | --- | --- |
| `vw` | 1.0 | `--vw` | Bubble wall speed in units of the speed of light |
| `gstar` | 106.75 | `--gstar` | Effective number of relativistic degrees of freedom |
| `pf_p` | 0.70 | `--pf-p` | False-vacuum fraction at percolation |
| `pf_f` | 0.01 | `--pf-f` | False-vacuum fraction at completion |
| `vacuum` | `True` | `--no-vacuum` to disable | Include vacuum energy in the Hubble rate |

The calculation assumes adiabatic cooling, $dT/dt=-HT$, with constant relativistic degrees of freedom. It neglects reheating and quantum tunneling.

### Expansion rate and transition strength

$$
H^2=\frac{\rho_{\rm rad}+\rho_{\rm vac}}{3\bar M_{\rm Pl}^2},\qquad
\rho_{\rm rad}=\frac{\pi^2}{30}g_*T^4,\qquad
\bar M_{\rm Pl}=2.435\times10^{18}\,\mathrm{GeV}.
$$

The constant vacuum energy is the zero-temperature potential difference between the two phase branches, with the true vacuum set to zero energy. If the false vacuum loses stability at finite temperature, the calculation formally continues that stationary branch to zero temperature. Setting `vacuum=False` removes the vacuum term from $H$.

For $\Delta V=V_{\rm false}-V_{\rm true}$, the code evaluates the trace anomaly difference at the finite-temperature minima. It retains the sign of the action derivative in the inverse duration.

$$
\alpha=\frac{\Delta V-(T/4)\,d\Delta V/dT}{\rho_{\rm rad}},\qquad
\frac{\beta}{H}=T\frac{dB}{dT},\qquad
\beta=HT\frac{dB}{dT}.
$$

### Nucleation, percolation, and completion

The nucleation temperature `TN` satisfies

$$
\int_{T_N}^{T_c}\frac{\Gamma(T)}{T H(T)^4}\,dT=1,\qquad
\Gamma(T)=T^4\left(\frac{B(T)}{2\pi}\right)^{3/2}e^{-B(T)}.
$$

The separate quantity `T140` gives the first crossing of $B=140$ as the Universe cools. The false-vacuum fraction is $P_f(T)=e^{-I(T)}$, where

$$
I(T)=\frac{4\pi}{3}\int_T^{T_c}
\frac{\Gamma(T')R(T,T')^3}{T'^4H(T')}\,dT',\qquad
R(T,T')=\int_T^{T'}\frac{v_w}{H(x)}\,dx.
$$

`TP` and `TF` give the first temperatures at which $P_f$ falls to `pf_p` and `pf_f`, respectively. The method `shrinking(T)` checks whether the physical false-vacuum volume decreases, equivalently $-T\,dI/dT>3$. The flag `completed` requires both a finite `TF` and decreasing false-vacuum volume at that temperature.

## Numerical range and limitations

The integration grid spans $10^{-8}\le u\le1-10^{-8}$, where $u=(T-T_{\min})/(T_c-T_{\min})$. The code refines the grid near nucleation and returns `None` for thresholds that the system never reaches within the integration range.

The two-field training grid covers $0.012\le u\le0.975$. Predictions closer to either endpoint involve extrapolation. For $T_{\min}>0$, the two-field fit approaches a positive value at the lower endpoint even as the physical barrier disappears. Check strongly supercooled transitions, cases without thermal nucleation, and predictions near the stability limit independently.

The pretrained weights come from the action networks in `thermal-action-1d` 0.2.0 and `ssm-ht-action` 0.1.0.
