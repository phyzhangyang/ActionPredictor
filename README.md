# ActionPredictor

ActionPredictor predicts thermal bounce actions $S_3(T)$ and phase-transition observables. Choose a pretrained model for a quartic potential, the [Abelian Higgs model](#abelian-higgs-model) or a singlet extension of the Standard Model, or [train a network on your own curves](#train-a-custom-model).

## Citation

If you use ActionPredictor, please cite the original paper.

Ligong Bian, Hongxin Wang, Yang Xiao, Ji-Chong Yang, Jin Min Yang, and Yang Zhang, *Enhancing phase transition calculations with fitting and neural network*, **JHEP 08 (2026) 046**. [Journal article](https://doi.org/10.1007/JHEP08%282026%29046) · [arXiv:2510.10667](https://arxiv.org/abs/2510.10667)

<details>
<summary>BibTeX from INSPIRE</summary>

```bibtex
@article{Bian:2025yfj,
    author = "Bian, Ligong and Wang, Hongxin and Xiao, Yang and Yang, Ji-Chong and Yang, Jin Min and Zhang, Yang",
    title = "{Enhancing phase transition calculations with fitting and neural network}",
    eprint = "2510.10667",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    doi = "10.1007/JHEP08(2026)046",
    journal = "JHEP",
    volume = "08",
    pages = "046",
    year = "2026"
}
```

</details>

## Quick start

Use Python 3.9+ with NumPy and SciPy for training and prediction. Matplotlib is optional for plotting.

Run these commands from the **parent directory** of `ActionPredictor`. If you downloaded the GitHub ZIP, rename the extracted folder to `ActionPredictor` first.

```sh
python -m pip install numpy scipy matplotlib
python -m ActionPredictor Quartic 100 -10 0.1 0.1
python -m ActionPredictor AbelianHiggs 100 0.1 0.001 -T 475 480
python -m ActionPredictor SSM_HT 65 0.1 0.3
python -m ActionPredictor SSM_HT 65 0.1 0.3 -T 55 60
python -m ActionPredictor SSM_HT 65 0.1 0.3 --vw 0.6 --save action.dat --plot curve.png
python -m ActionPredictor SSM_HT 65 0.1 0.3 --no-vacuum
python -m ActionPredictor SSM_OS 65 0.1 0.3 --bounds 109.78131538 66.20590210 -T 80 85 90
```

Use `-T` for individual temperatures or omit it for a transition summary. Use `--plot` alone to display the curve.

## Python API

```python
from ActionPredictor import Quartic, SSM_HT, SSM_OS

q = Quartic(m2=100, kappa=-10, lam=0.1, c=0.1)
m = SSM_HT(ms=65, ls=0.1, lhs=0.3, vacuum=True, vw=1.0)
s = SSM_OS(ms=65, ls=0.1, lhs=0.3, Tc=109.78131538, Tmin=66.20590210)

print(q.S3_over_T(50))  # 11.569584
print(s.S3_over_T(85))  # 146.47718
print(m.is_FOPT, m.Tc, m.Tmin)
print(m.S3_over_T([55, 60]), m.S3(60), m.dS3_over_T(60))
print(m.coefficients)
print(m.TN, m.TP, m.TF, m.completed)

if m.TP is not None:
    print(m.beta_over_H(m.TP), m.beta(m.TP), m.alpha(m.TP))
    print(m.H(m.TP), m.false_vacuum_fraction(m.TP), m.shrinking(m.TP))

m.summary()
m.save("action.dat")
m.plot("curve.png")
```

Temperatures, fields, $S_3$, $H$, and $\beta$ are in GeV. For $B=S_3/T$, `dS3_over_T(T)` returns $dB/dT$ in inverse GeV. `save` writes $T$, $S_3$, $B$, and $\beta/H$. Create a new instance to change parameters.

## Models and prediction accuracy

- [Quartic](Quartic.py) models decay from the origin in $V=(cT^2-m^2)\phi^2+\kappa\phi^3+\lambda\phi^4$. Pass the squared mass as `m2` in GeV². The valid interval is $T_{\min}\le T<T_c$.
- [SSM_HT](SSM_HT.py) computes the transition conditions and temperatures analytically in the high-temperature $Z_2$-symmetric singlet model. Check `is_FOPT` before querying the action. Both singlet models require $T_{\min}<T<T_c$.

| Model | Training ranges |
| --- | --- |
| `Quartic` | `m2` 0.01617–200 GeV², `kappa` −30 to −0.457 GeV, `lam` 0.001187–2, `c` 0.002919–2 |
| `SSM_HT`, `SSM_OS` | Singlet mass `ms` 10–120 GeV, singlet coupling `ls` 0.01–0.20, portal coupling `lhs` 0.15–0.60 |

**Improvements since the paper.** The quartic and singlet models use $T_c$ and $T_{\min}$ from the potential. The default networks learn from numerical values of $\log B$ and predict seven positive coefficients of a sixth-degree Bernstein polynomial.

**Held-out results for the Bernstein networks**

| Model | Curves passing | Median error | 90th percentile error |
| --- | ---: | ---: | ---: |
| `Quartic` | 1,578/1,578 (100%) | 0.205% | 0.448% |
| `SSM_HT` | 326/326 (100%) | 0.675% | 1.429% |
| `SSM_OS` | 381/382 (99.74%) | 0.805% | 2.161% |

A curve passes if its integrated relative $L^2$ error is at most 10% over all valid points with $1\le B\le1000$. Each singlet model was tested on 512 new potentials at 16 temperatures each. Only curves with at least four points in this window enter the table. These tests measure action accuracy. Derived observables require separate validation.

Near $T_{\min}$, the positive polynomial can overestimate small actions. For the default `SSM_OS` model, 66.3% of individual points in the lowest tenth of the interval were within 10%, compared with 97.4% elsewhere. For `SSM_HT`, values outside $0.012\le (T-T_{\min})/(T_c-T_{\min})\le0.975$ are extrapolations.

## Abelian Higgs model

[AbelianHiggs](AbelianHiggs.py) predicts $B=S_3/T=B_0+B_1$ for a charge-one scalar with $\mu^2=-M^2/2$. Enter $M$ in GeV and the couplings at scale $M$. The supported range is $0.07\le g^2\le0.14$ and $0.0005\le\lambda\le0.0015$. The second argument is **the squared gauge coupling**.

```python
from ActionPredictor import AbelianHiggs

ah = AbelianHiggs(M=100, g2=0.1, lam=0.001)
print(ah.Tmin, ah.Tc, ah.action_bounds)
print(ah.B0(475), ah.B1(475), ah.S3_over_T(475))  # 238.06, -142.09, 95.97
print(ah.TN, ah.TP, ah.TF, ah.beta_over_H(ah.TP), ah.alpha(ah.TP))
```

The implementation follows [Löfgren et al.](https://doi.org/10.1103/PhysRevLett.130.251801) and the [three-dimensional EFT calculation](https://arxiv.org/abs/2112.08912), Eqs. (3.22)–(3.24) and Appendix A. Couplings run to $T$ at one loop. We choose the 3D scale so that the NLO potential difference vanishes at LO degeneracy for the matched couplings. The NLO term includes both the potential and the gradient correction on the LO bounce. A single hidden layer with 384 fixed tanh units and two trained linear outputs predicts the rescaled integrals. A cubic spline gives $dB/dT$.

`Tmin` and `Tc` denote the LO spinodal and degeneracy temperatures. `component_bounds` covers $0.15\le q\le0.95$, where $q$ is the LO curvature at the origin divided by its critical value at the same matched couplings. `B0` and `B1` are available throughout this interval. The sum can become negative at low temperature. `S3_over_T` and the transition integrals use `action_bounds`, from $B=1$ to $q=0.95$. Large $\lvert B_1\rvert/B_0$ signals poor perturbative convergence. The free-energy gap for $\alpha$ uses the LO and NLO potentials at the LO minima. The default vacuum energy in $H$ is the tree-level gap $M^4/(16\lambda)$.

**Validation.** Training used 8,192 direct bounce solutions. On 512 independent curves with 16 temperatures each, all passed the relative $L^2$ test above (6,613 points in the action window). The median relative error was $3.0\times10^{-8}$ as a fraction. This measures interpolation of the chosen EFT calculation. Theoretical uncertainties can be much larger. At the example point, $B(475)$ and $B(480)$ differ by about −2.6% and +1.1% from the [published Fig. 1](https://journals.aps.org/prl/pdf/10.1103/PhysRevLett.130.251801#page=6) read from the plot. Agreement deteriorates near the low-temperature endpoint.

## SSM_OS and PhaseTracer

For [SSM_OS](SSM_OS.py), **you must supply both `Tc` and `Tmin`** in GeV for the same $(0,w)\to(v_h,0)$ transition. Obtain both values from PhaseTracer's [xSM_OSlike model](https://github.com/PhaseTracer/PhaseTracer/blob/918f305f979052f41f91525b03664c77abad0ed1/EffectivePotential/include/models/xSM_OSlike.hpp) in Landau gauge with Parwani resummation (flag 1).

### Choosing an SSM_OS predictor

Use `method="bernstein"` (default) or select one of two experimental networks. The CLI accepts `--method plus6` or `--method pointwise`.

```python
from ActionPredictor import SSM_OS

s = SSM_OS(65, 0.1, 0.3, Tc=109.78131538, Tmin=66.20590210, method="pointwise")
print(s.S3_over_T([80, 85, 90]), s.beta_over_H(85))
```

Let $u=(T-T_{\min})/(T_c-T_{\min})$ and $R=(T/T_c)(1-u)^2 B(T)$.

- `plus6` predicts the whole curve in one pass. It uses $\log R=P_6(u)+p\log u$, where $P_6$ is a sixth-degree Bernstein polynomial. For this method, `coefficients` returns the seven polynomial coefficients and the nonnegative power $p$, fixed to zero for $T_{\min}=0$.
- `pointwise` evaluates an MLP at each requested temperature to predict $\log R$. It accepts arrays and computes derivatives by the chain rule. It has no curve coefficients.

**Curve accuracy.** We compared all three methods on the same 382 eligible curves (4,561 temperatures) using the relative $L^2$ criterion above. We reused this sample during method development. The sampled range was $0.04\le u\le0.94$.

| Method | Curves passing | Median error | 90th percentile error |
| --- | ---: | ---: | ---: |
| `bernstein` | 381/382 | 0.805% | 2.161% |
| `plus6` | 381/382 | 0.429% | 1.366% |
| `pointwise` | 382/382 | 0.362% | 1.287% |

**PhaseTracer tolerance check.** We recomputed $B$ at one fixed temperature per potential near $B=140$ with shooting tolerances `xtol` and `phitol` set to $10^{-4}$, $10^{-5}$ and $10^{-6}$. Of 96 points, 83 had consistent bounds, `fRatio` at most 0.05 in all runs and agreement within 1% between the two tightest runs. Against the tightest reference, median absolute relative errors were 1.035% (Bernstein), 0.685% (Plus6) and 0.381% (pointwise). The pointwise median was 0.368% at the default tolerance. This check cannot rule out systematic errors shared by all three solver runs.

## Transition observables

| Output | Definition |
| --- | --- |
| `TN` | One nucleated bubble per Hubble volume on average |
| `TP`, `TF` | False-vacuum fraction reaches 0.70 and 0.01, respectively |
| `completed` | The physical false-vacuum volume is shrinking at `TF` |
| `beta_over_H(T)` | $T\,dB/dT$ |
| `alpha(T)` | $(\Delta V-\frac{T}{4}\frac{d\Delta V}{dT})/\rho_{\rm rad}$, with $\Delta V=V_{\rm false}-V_{\rm true}$ |

For `SSM_OS` and `Custom`, the default is radiation only. Supply `rho_vac` in GeV⁴ for vacuum energy. To compute $\alpha$, supply `delta_v` with at least four $(T,\Delta V)$ pairs in increasing temperature order covering $[T_{\min},T_c]$. The CLI accepts `--rho-vac` and `--delta-v gap.dat` (two whitespace-separated columns). Without the table, the summary shows `n/a` for $\alpha$.

Unreached temperature thresholds return `None`. The calculation assumes adiabatic cooling. The defaults are `vw=1`, `gstar=106.75`, `pf_p=0.70`, and `pf_f=0.01`. By default, $H$ includes the zero-temperature energy gap when available. Use `vacuum=False` or `--no-vacuum` for radiation alone. [Calculation details](Transition.py)

## Train a custom model

Supply numerical curves and the bounds of the same transition. Each row of `curves.npz` describes one parameter point.

| Array | Shape | Contents |
| --- | --- | --- |
| `params` | N × D | Model inputs in a fixed column order |
| `tc`, `tmin` | N each | External bounds in GeV with `0 <= tmin < tc` |
| `temp`, `target` | N × M each | Temperatures strictly inside the bounds and positive $S_3/T$ values |
| `mask` | N × M | Optional boolean mask of usable nodes. Otherwise use `NaN` in `target` for missing values |
| `split` | N | Optional labels 0 for training, 1 for validation, 2 for testing |
| `scale` | N or N × 7 | Optional positive coefficient factors known at prediction time |

```sh
python -m ActionPredictor fit curves.npz -o fits.npz
python -m ActionPredictor train curves.npz -o MyModel.npz
python -m ActionPredictor score independent.npz MyModel.npz
python -m ActionPredictor Custom MyModel.npz --params 65 0.1 0.3 --bounds 109.78 66.21 -T 80 85 90
```

The last command illustrates three inputs. Use your own parameter order, units and bounds. If the original file contains $S_3$, add `--quantity S3` when reading it. To build a file from unequal grids, use `Curves.from_curves(params, tc, tmin, curves).save("curves.npz")` with a list of two-column arrays $(T,S_3/T)$.

```python
from ActionPredictor import Curves, Custom, fit, train

data = Curves.load("curves.npz")
coefficients = fit(data)  # optional, one row per curve
network = train(data, epochs=500)
network.save("MyModel.npz")
print(network.report)

m = Custom("MyModel.npz", params=[65, 0.1, 0.3], Tc=109.78, Tmin=66.21)
print(m.S3_over_T(85), m.TN, m.TP, m.TF)
m.summary()
```

For repeated predictions, pass `network` directly to `Custom` or load it once with `Model.load(path)` from `ActionPredictor`. Both bounds are required for each point, with $T_{\min}<T<T_c$. If you trained with coefficient factors, provide the corresponding `scale` or `--scale` at prediction time.

With $u=(T-T_{\min})/(T_c-T_{\min})$, the curve has the form

$$
B(T)=\frac{T_c}{T}\frac{u^p}{(1-u)^2}\sum_{k=0}^6 b_k {6\choose k}u^k(1-u)^{6-k}.
$$

- `fit` uses nonnegative least squares on each curve and saves coefficients and same-node errors. The default is $p=0$. For a known lower-endpoint power, use the same `--power` for fitting and training, e.g. `--power 1.5` for the quartic.
- `train` learns directly from the original curves using a loss on $\log B$. It saves the best validation checkpoint. Defaults are two 96-unit SiLU layers, 500 epochs and batches of 256 curves. Use `--features-only` to supply all network features through `params`. Otherwise the network also uses transformed inputs and temperature ratios.
- The automatic split groups identical inputs and assigns about 80/10/10 percent to training, validation and testing. Fitting and training skip curves with fewer than four valid nodes. `score` evaluates **all** supplied rows using the [curve error metric](#models-and-prediction-accuracy). Use an independent file to measure prediction accuracy.
