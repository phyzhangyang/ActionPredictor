# ActionPredictor

ActionPredictor predicts the thermal bounce action $S_3(T)$ for a one-field quartic potential and a two-field singlet model in the high-temperature and OS-like schemes.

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

Use Python 3.9+ with NumPy and SciPy. All three pretrained networks run offline. Matplotlib is optional for plotting.

Run these commands from the **parent directory** of `ActionPredictor`. If you downloaded the GitHub ZIP, rename the extracted folder to `ActionPredictor` first.

```sh
python -m pip install numpy scipy matplotlib
python -m ActionPredictor Quartic 100 -10 0.1 0.1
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
print(m.T140, m.TN, m.TP, m.TF, m.completed)

if m.TP is not None:
    print(m.beta_over_H(m.TP), m.beta(m.TP), m.alpha(m.TP))
    print(m.H(m.TP), m.false_vacuum_fraction(m.TP), m.shrinking(m.TP))

m.summary()
m.save("action.dat")
m.plot("curve.png")
```

Temperatures, fields, $S_3$, $H$, and $\beta$ are in GeV. For $B=S_3/T$, `dS3_over_T(T)` returns $dB/dT$ in inverse GeV. `save` writes $T$, $S_3$, $B$, and $\beta/H$. Create a new instance to change parameters.

## SSM_OS and PhaseTracer

[SSM_OS](SSM_OS.py) uses PhaseTracer's public [xSM_OSlike model](https://github.com/PhaseTracer/PhaseTracer/blob/918f305f979052f41f91525b03664c77abad0ed1/EffectivePotential/include/models/xSM_OSlike.hpp) in Landau gauge with **Parwani** resummation (flag 1). The [stock example](https://github.com/PhaseTracer/PhaseTracer/blob/918f305f979052f41f91525b03664c77abad0ed1/example/xSM/run_xSM_OSlike.cpp) defaults to Arnold–Espinosa (flag 2) without arguments.

**Both `Tc` and `Tmin` are required.** Compute them with PhaseTracer first, then pass `--bounds Tc Tmin` or the Python arguments above. Use `tr.TC` and `max(tr.true_phase.T.front(), tr.false_phase.T.front())` for the same $(0,w)\to(v_h,0)$ transition, without an offset. Require $T_{\min}\ge0$ and $T_c-T_{\min}\ge2$ GeV. The network needs no numerical bounce values.

To obtain the bounds, copy [phase_endpoints.cpp](phase_endpoints.cpp) into `example/xSM/` of PhaseTracer revision `918f305`, add `add_executable(phase_endpoints phase_endpoints.cpp)` to that directory's `CMakeLists.txt`, and build the target with the example's dependencies. The driver selects the largest $\gamma\ge0.1$ in this channel. The first output line gives `bounds Tc Tmin`.

```sh
/path/to/PhaseTracer/bin/phase_endpoints 65 0.1 0.3
python -m ActionPredictor SSM_OS 65 0.1 0.3 --bounds 109.78131538 66.20590210 \
    --phase-tracer /path/to/PhaseTracer/bin/phase_endpoints
```

```python
from ActionPredictor import SSM_OS
s = SSM_OS.from_phasetracer(65, 0.1, 0.3, "/path/to/PhaseTracer/bin/phase_endpoints",
                            Tc=109.78131538, Tmin=66.20590210)
s.summary()
```

The optional `--phase-tracer` and `from_phasetracer` interfaces check both supplied bounds against the driver output within $10^{-6}$ GeV and use the full-precision values. Use the output of your own build. The driver supplies the zero-temperature energy gap for $H$ and 65 samples of $\Delta V(T)$ for a cubic spline used in $\alpha$. With **bounds alone**, $H$ uses radiation only and $\alpha$ is unavailable. To provide these data manually, use `rho_vac` (`--rho-vac`) in GeV⁴ and the Python argument `delta_v` with ordered $(T,\Delta V)$ rows covering the interval.

## Models and prediction accuracy

- [Quartic](Quartic.py) models decay from the origin in $V=(cT^2-m^2)\phi^2+\kappa\phi^3+\lambda\phi^4$. Pass the squared mass as `m2` in GeV². The valid interval is $T_{\min}\le T<T_c$.
- [SSM_HT](SSM_HT.py) computes the transition conditions and temperatures analytically in the high-temperature $Z_2$-symmetric singlet model. Check `is_FOPT` before querying the action. Both singlet models require $T_{\min}<T<T_c$.

| Model | Training ranges |
| --- | --- |
| `Quartic` | `m2` 0.01617–200 GeV², `kappa` −30 to −0.457 GeV, `lam` 0.001187–2, `c` 0.002919–2 |
| `SSM_HT`, `SSM_OS` | Singlet mass `ms` 10–120 GeV, singlet coupling `ls` 0.01–0.20, portal coupling `lhs` 0.15–0.60 |

**Improvements since the paper.** Each model uses $T_c$ and $T_{\min}$ from the potential. One network predicts seven positive coefficients of a sixth-degree Bernstein polynomial, trained on $\log B$ from numerical bounce solutions.

**Held-out results for the current models**

| Model | Curves passing | Median error | 90th percentile error |
| --- | ---: | ---: | ---: |
| `Quartic` | 1,578/1,578 (100%) | 0.205% | 0.448% |
| `SSM_HT` | 326/326 (100%) | 0.675% | 1.429% |
| `SSM_OS` | 381/382 (99.74%) | 0.805% | 2.161% |

A curve passes if its integrated relative $L^2$ error is at most 10% over all valid points with $1\le B\le1000$. Each singlet model was tested on 512 new potentials at 16 temperatures each. Only curves with at least four points in this window enter the table. These tests measure action accuracy. Derived observables require separate validation.

Near $T_{\min}$, the positive polynomial can overestimate small actions. For `SSM_OS`, 66.3% of individual points in the lowest tenth of the interval were within 10%, compared with 97.4% elsewhere. For `SSM_HT`, values outside $0.012\le (T-T_{\min})/(T_c-T_{\min})\le0.975$ are extrapolations.

## Transition observables

| Output | Definition |
| --- | --- |
| `TN` | One nucleated bubble per Hubble volume on average |
| `T140` | First crossing of $B=140$ during cooling |
| `TP`, `TF` | False-vacuum fraction reaches 0.70 and 0.01, respectively |
| `completed` | The physical false-vacuum volume is shrinking at `TF` |
| `beta_over_H(T)` | $T\,dB/dT$ |
| `alpha(T)` | $(\Delta V-\frac{T}{4}\frac{d\Delta V}{dT})/\rho_{\rm rad}$, with $\Delta V=V_{\rm false}-V_{\rm true}$ |

Unreached temperature thresholds return `None`. The calculation assumes adiabatic cooling. The defaults are `vw=1`, `gstar=106.75`, `pf_p=0.70`, and `pf_f=0.01`. By default, $H$ includes the zero-temperature energy gap when available. Use `vacuum=False` or `--no-vacuum` for radiation alone. [Calculation details](Transition.py)
