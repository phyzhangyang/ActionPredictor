# ActionPredictor

用预训练的六阶正系数 Bernstein 曲线预测热泡作用量，解析计算温区、作用量导数和相变强度，再按成核率与泡增长积分计算相变温度。需要 Python 3.9+、NumPy 和 SciPy，绘图另需 Matplotlib。

解压后在包含 ActionPredictor 文件夹的目录执行命令，或将该父目录加入 PYTHONPATH。推理可离线运行。

```sh
python -m pip install numpy scipy matplotlib
python -m ActionPredictor Quartic 100 -10 0.1 0.1
python -m ActionPredictor SSM_HT 65 0.1 0.3
python -m ActionPredictor SSM_HT 65 0.1 0.3 -T 55 60
python -m ActionPredictor SSM_HT 65 0.1 0.3 --vw 0.6 --save action.dat --plot curve.png
python -m ActionPredictor SSM_HT 65 0.1 0.3 --no-vacuum
```

省略 -T 时打印相变汇总，指定 -T 时按温度输出。--plot 单独使用会显示图形。--gstar、--pf-p、--pf-f 可修改相对论自由度和假真空阈值。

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

温度、场、S3、H 和 beta 用 GeV，势能密度用 GeV⁴。dS3_over_T 是 d(S3/T)/dT，单位 GeV⁻¹。save 输出 T、S3、S3/T、beta/H。系数和积分按需缓存，参数改变时创建新对象。

## 解析相结构

Quartic 的势为 V=(cT²−m²)φ²+κφ³+λφ⁴，m2 输入质量平方，要求 m²、λ、c 为正且 κ<0。Tc²=(m²+κ²/(4λ))/c，Tmin²=m²/c。查询区间为 [Tmin,Tc)。训练扫描的边际范围约为 m²∈[0.01617,200]、κ∈[−30,−0.457]、λ∈[0.001187,2]、c∈[0.002919,2]。区间外属于外推。q.potential(phi,T) 返回解析势。

SSM_HT 采用 Z₂ 对称高温势，研究 (0,w) 到 (v_h,0) 的一阶相变。ms 是电弱真空处的单态质量。作用量网络范围为 ms∈[10,120]、ls∈[0.01,0.20]、lhs∈[0.15,0.60]。m.potential(h,s,T) 返回解析势。

V=−A_h h²/2−A_s s²/2+λ_h h⁴/4+ls s⁴/4+lhs h²s²/4，其中 A_i=a_i−c_i T²，a_h=m_h²/2，λ_h=a_h/v²，a_s=lhs v²/2−ms²。热质量系数和标准模型常数见 SSM_HT.py。

令 r=√(λ_h/ls)。解析检查 a_s>0、a_h>r a_s、c_h>r c_s、c_h a_s>c_s a_h 和 lhs>2√(λ_h ls)。Tc²=(a_h−r a_s)/(c_h−r c_s)。当 n=a_h−lhs a_s/(2ls)>0 时，Tmin²=n/(c_h−lhs c_s/(2ls))，否则 Tmin=0。查询区间为 (Tmin,Tc)。is_FOPT 只表示存在所选相变通道。无此通道时端点及相变温度返回 None。

## 宇宙学约定

- 默认 vw=1、gstar=106.75、pf_p=0.70、pf_f=0.01、vacuum=True。使用常数自由度及绝热冷却 dT/dt=−HT，忽略再加热和量子隧穿。
- H²=(ρrad+ρvac)/(3 M²)，M=2.435×10¹⁸ GeV，ρrad=π²gstar T⁴/30。ρvac 取零温两条相分支的势差，真相能量平移至零。若假相在有限温度失稳，使用该驻点分支向零温的形式延拓。这是常数真空能近似。vacuum=False 只在 H 中去掉该项。
- ΔV=V假−V真，α=(ΔV−T dΔV/dT /4)/ρrad，使用有限温度极小值和解析导数。B=S3/T，β/H=T dB/dT，β=H·(β/H)，采用作用量导数约定，保留符号。
- Γ=T⁴(B/2π)^(3/2) exp(−B)。TN 满足从 TN 到 Tc 的 Γ/(T H⁴) 温度积分为 1。T140 单独记录降温时首次 B=140 的温度。
- P假=exp(−I)，I=(4π/3)∫[T,Tc] dT' Γ(T')R³/(T'⁴H(T'))，R=∫[T,T'] vw/H(x) dx。TP 和 TF 为 P假 首次降至 pf_p 和 pf_f 的温度。shrinking 检查 −T dI/dT>3。completed 要求存在 TF 且该处假真空物理体积在缩小。
- 数值积分在归一化温度 u=(T−Tmin)/(Tc−Tmin) 的 [10⁻⁸,1−10⁻⁸] 内对成核区加密。未达到阈值返回 None。二维训练网格为 0.012 至 0.975，靠近端点的结果含外推。Tmin>0 时二维拟合在失稳点趋于正值，不能用该极限描述势垒消失。强过冷、无热成核或靠近失稳点的情形需要单独核查。
- 权重来自 thermal-action-1d 0.2.0 和 ssm-ht-action 0.1.0 的作用量网络。训练标签检验针对 B，派生温度和导数的物理误差需要额外的打靶验证。
