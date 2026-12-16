# ActionPredictor

ActionPredictor predicts the thermal bounce action $S_3(T)$ and the ratio $B(T)=S_3(T)/T$ for a one-field quartic potential and a two-field, high-temperature singlet model.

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

Use Python 3.9+ with NumPy and SciPy. Both pretrained models run offline. Matplotlib is optional for plotting.

Run these commands from the **parent directory** of `ActionPredictor`. If you downloaded the GitHub ZIP, rename the extracted folder to `ActionPredictor` first.

```sh
python -m pip install numpy scipy matplotlib
python -m ActionPredictor Quartic 100 -10 0.1 0.1
python -m ActionPredictor SSM_HT 65 0.1 0.3
python -m ActionPredictor SSM_HT 65 0.1 0.3 -T 55 60
python -m ActionPredictor SSM_HT 65 0.1 0.3 --vw 0.6 --save action.dat --plot curve.png
python -m ActionPredictor SSM_HT 65 0.1 0.3 --no-vacuum
```

Use `-T` for individual temperatures or omit it for a transition summary. Use `--plot` alone to display the curve.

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

Temperatures, fields, $S_3$, $H$, and $\beta$ are in GeV. `dS3_over_T(T)` returns $dB/dT$ in inverse GeV. `save` writes $T$, $S_3$, $B$, and $\beta/H$. Create a new instance to change parameters.

## Models and prediction accuracy

- [Quartic](Quartic.py) models decay from the origin in $V=(cT^2-m^2)\phi^2+\kappa\phi^3+\lambda\phi^4$. Pass the squared mass as `m2` in GeV². The valid interval is $T_{\min}\le T<T_c$.
- [SSM_HT](SSM_HT.py) models the transition $(0,w)\to(v_h,0)$ in the high-temperature $Z_2$-symmetric singlet model. The valid interval is $T_{\min}<T<T_c$. Check `is_FOPT` before querying the action.

| Model | Training ranges |
| --- | --- |
| `Quartic` | `m2` 0.01617–200 GeV², `kappa` −30 to −0.457 GeV, `lam` 0.001187–2, `c` 0.002919–2 |
| `SSM_HT` | Singlet mass `ms` 10–120 GeV, singlet coupling `ls` 0.01–0.20, portal coupling `lhs` 0.15–0.60 |

**Improvements since the paper.** Both models use the exact $T_c$ and $T_{\min}$ from the potential. A single network per model predicts seven positive coefficients of a sixth-degree Bernstein polynomial. Training minimizes the error in $\log B$ against numerical bounce solutions.

**Held-out results for the current models**

| Model | Curves passing | Median error | 90th percentile error |
| --- | ---: | ---: | ---: |
| `Quartic` | 1,578/1,578 (100%) | 0.205% | 0.448% |
| `SSM_HT` | 149/149 (100%) | 0.689% | 1.575% |

A curve passes if it covers all reference points with $1\le B\le1000$ and its integrated relative $L^2$ error is at most 10%. Of 256 held-out singlet curves, 149 had the required four or more valid points in this window. These results measure action accuracy. Derived temperatures and derivatives require separate validation.

For `SSM_HT`, the training grid spans $0.012\le (T-T_{\min})/(T_c-T_{\min})\le0.975$. Values outside this range are extrapolations. When $T_{\min}>0$, the fit stays positive even as the barrier disappears.

## Transition observables

| Output | Definition |
| --- | --- |
| `TN` | One nucleated bubble per Hubble volume on average |
| `T140` | First crossing of $B=140$ during cooling |
| `TP`, `TF` | False-vacuum fraction reaches 0.70 and 0.01, respectively |
| `completed` | The physical false-vacuum volume is shrinking at `TF` |
| `beta_over_H(T)` | $T\,dB/dT$ |
| `alpha(T)` | $(\Delta V-\frac{T}{4}\frac{d\Delta V}{dT})/\rho_{\rm rad}$, with $\Delta V=V_{\rm false}-V_{\rm true}$ |

Unreached temperature thresholds return `None`. The calculation assumes adiabatic cooling. The defaults are `vw=1`, `gstar=106.75`, `pf_p=0.70`, and `pf_f=0.01`. By default, $H$ includes a constant vacuum energy equal to the zero-temperature potential difference between the two branches. Use `vacuum=False` or `--no-vacuum` for radiation alone. [Calculation details](Transition.py)
