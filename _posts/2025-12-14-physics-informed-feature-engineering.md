---
title: Physics-Informed Feature Engineering
description: A comprehensive guide to energy forms, SI measurement standards, and practical feature engineering strategies for data scientists building physics-aware ML models with real-world battery discharge example
date: 2025-12-14
categories:
  - Physics
  - Data Science
  - Machine Learning
tags:
  - Energy Forms
  - SI Units
  - Measurement
  - Feature Engineering
  - Dimensional Analysis
  - Physics-Informed ML
  - Battery Modeling
math: true
mermaid: true
reading_time: 18 min
image:
  path: /assets/img/panels/panel13@4x.webp
audio: /assets/audio/physics-informed-feature-engineering.mp3
listen_summary: "A 6-minute talk, not the article itself"
---

# Physics-Informed Feature Engineering
{: #physics-informed-feature-engineering }

How do you build ML models that respect the laws of physics? A model given volts, amps and seconds has to rediscover that their product is an energy. A feature built from first principles hands it that knowledge.

**The Problem**: Raw sensor data lacks physical structure. Standard feature engineering ignores dimensional consistency, causing models to fail when conditions change.

**The Solution**: Convert to SI units → derive physics-based quantities → create dimensionless groups → search and test them out of range.

---

---

## 1. Why energy keeps coming back

Energy is the universal currency of physical processes. It shows up in every field for a few precise reasons, and each one gives a kind of feature.

### 1.1 It is conserved

If the laws of a system do not change with time, one quantity of that system stays constant. That is Noether's theorem, and the quantity is energy. A mass on a spring trades motion for position and back:

$$E = \class{m-sig}{\underbrace{\tfrac{1}{2} m v^2}_{\text{motion}}} + \class{m-wgt}{\underbrace{\tfrac{1}{2} k x^2}_{\text{position}}} = \class{m-flt}{\text{constant}}$$

![Energy of a mass on a spring, without and with friction](/assets/img/graphics/post_13/dark/energy-oscillator.webp){: .dark }
![Energy of a mass on a spring, without and with friction](/assets/img/graphics/post_13/light/energy-oscillator.webp){: .light }

The position $$x(t)$$ never stops changing; the total does not move. With friction the swing dies, and what motion and position lose is found again as heat. For a model this means: two states far apart in the raw columns can be the same state in energy.

### 1.2 It is a common currency

You cannot add volts to kelvins. You can add the energies they stand for. Energy, the ability to do work or cause change, moves from one form to another and is never created or destroyed. For a data scientist, a form of energy is a recipe that turns sensor columns into joules:

| Form | Formula | What you measure | Constant needed |
| --- | --- | --- | --- |
| Kinetic (motion) | $$\tfrac{1}{2} m \class{m-res}{v}^2$$ | <span class="m-res">speed</span> | mass $$m$$ |
| Gravity | $$m g \class{m-res}{h}$$ | <span class="m-res">height</span> | $$m$$, gravity $$g$$ |
| Elastic | $$\tfrac{1}{2} k \class{m-res}{x}^2$$ | <span class="m-res">stretch</span> | stiffness $$k$$ |
| Electrical | $$\int \class{m-res}{V I} \, dt$$ | <span class="m-res">voltage, current</span> | none |
| Thermal | $$C \, \class{m-res}{\Delta T}$$ | <span class="m-res">temperature change</span> | heat capacity $$C$$ |
| Radiant (light) | $$h \class{m-res}{\nu}$$ per photon | <span class="m-res">frequency</span> | Planck constant $$h$$ |

A conversion is never complete: what is "lost" usually shows up as heat. That loss is often the feature that tells a healthy machine from a worn one.

### 1.3 A balance is a feature

Conservation can be written for any part of a system you can draw a border around:

$$\class{m-cur}{\text{residual}} = \class{m-flt}{E_{\text{in}}} - \class{m-sig}{E_{\text{out}}} - E_{\text{stored}} - \class{m-src}{E_{\text{lost}}}$$

For a discharging battery, the chemical energy released is $$\class{m-flt}{\int \mathrm{OCV} \cdot I \, dt}$$, where the open-circuit voltage $$\mathrm{OCV}$$ is the voltage with no load. It splits into what reaches the terminals, $$\class{m-sig}{\int V I\,dt}$$, and heat in the internal resistance, $$\class{m-src}{\int I^2 R_{\text{int}}\,dt}$$.

![Where the chemical energy of a battery goes, and the residual when the current sensor drifts](/assets/img/graphics/post_13/dark/energy-balance.webp){: .dark }
![Where the chemical energy of a battery goes, and the residual when the current sensor drifts](/assets/img/graphics/post_13/light/energy-balance.webp){: .light }

With good sensors the residual is zero. Here the simulated current sensor slowly reads up to 3 % high: no single column looks wrong, and the residual walks away from zero. A non-zero residual means a loss you forgot, a fault, or a bad sensor.

### 1.4 The same energy in other fields

The energy of a signal, $$\sum_t x_t^2$$, has the quadratic form of $$\tfrac{1}{2}kx^2$$, and becomes joules only through a physical constant ($$V^2/R$$ in a resistor). Parseval's identity splits it across frequencies in [time series](/posts/big-time-series-fundamentals/), and filter banks collect it band by band in [acoustic features](/posts/acoustic-models/). Energy also sits in exponentials: the Boltzmann factor $$e^{-E/kT}$$ gives the Arrhenius rate $$e^{-E_a/R_g T}$$ used for battery ageing below, and a softmax with temperature is the same formula.

---

## 2. Units and dimensions

The **International System of Units (SI)**, from the French *Système international d'unités*, is the modern metric system and the world's most widely used measurement standard. It ensures global consistency in science, engineering, industry, and trade. The Bureau International des Poids et Mesures (BIPM) maintains the SI.

In this section a colour is a base unit.

### 2.1 Seven base units and their constants

Since 20 May 2019, the SI defines all units by fixing the exact numerical values of seven constants of nature. This makes the system universal, stable, and independent of physical artifacts.

| Quantity | Unit | Fixed by | Exact value |
| --- | --- | --- | --- |
| Time | <span class="si-icon si-s"></span> second $$\class{m-sig}{\mathrm{s}}$$ | caesium $$\Delta\nu_{\mathrm{Cs}}$$ | 9 192 631 770 Hz |
| Length | <span class="si-icon si-m"></span> metre $$\class{m-flt}{\mathrm{m}}$$ | speed of light $$c$$ | 299 792 458 m/s |
| Mass | <span class="si-icon si-kg"></span> kilogram $$\class{m-src}{\mathrm{kg}}$$ | Planck constant $$h$$ | 6.626 070 15 × 10⁻³⁴ J s |
| Current | <span class="si-icon si-A"></span> ampere $$\class{m-cur}{\mathrm{A}}$$ | elementary charge $$e$$ | 1.602 176 634 × 10⁻¹⁹ C |
| Temperature | <span class="si-icon si-K"></span> kelvin $$\class{m-wgt}{\mathrm{K}}$$ | Boltzmann constant $$k$$ | 1.380 649 × 10⁻²³ J/K |
| Amount | <span class="si-icon si-mol"></span> mole $$\mathrm{mol}$$ | Avogadro constant $$N_{\mathrm{A}}$$ | 6.022 140 76 × 10²³ mol⁻¹ |
| Light | <span class="si-icon si-cd"></span> candela $$\class{m-res}{\mathrm{cd}}$$ | luminous efficacy $$K_{\mathrm{cd}}$$ at 540 THz | 683 lm/W |

> Use the seven SI base units, and derived units built from them, to enforce consistency and comparability across datasets and models.
{: .prompt-info }

Each unit is fixed by giving one constant an exact value. An arrow means that the unit at its head is defined using the one at its tail:

![The seven SI base units, the constant that fixes each one, and which units each definition uses](/assets/img/graphics/post_13/dark/si-wheel.webp){: .dark }
![The seven SI base units, the constant that fixes each one, and which units each definition uses](/assets/img/graphics/post_13/light/si-wheel.webp){: .light }

### 2.2 Derived Units for Energy

| Quantity | Unit | In base units | Point |
| --- | --- | --- | --- |
| Energy | joule (J) | $$\class{m-src}{\mathrm{kg}} \cdot \class{m-flt}{\mathrm{m}^2} \cdot \class{m-sig}{\mathrm{s}^{-2}}$$ | $$(\class{m-src}{1}, \class{m-flt}{2}, \class{m-sig}{-2})$$ |
| Power | watt (W) | $$\class{m-src}{\mathrm{kg}} \cdot \class{m-flt}{\mathrm{m}^2} \cdot \class{m-sig}{\mathrm{s}^{-3}}$$ | $$(\class{m-src}{1}, \class{m-flt}{2}, \class{m-sig}{-3})$$ |
| Force | newton (N) | $$\class{m-src}{\mathrm{kg}} \cdot \class{m-flt}{\mathrm{m}} \cdot \class{m-sig}{\mathrm{s}^{-2}}$$ | $$(\class{m-src}{1}, \class{m-flt}{1}, \class{m-sig}{-2})$$ |
| Pressure | pascal (Pa) | $$\class{m-src}{\mathrm{kg}} \cdot \class{m-flt}{\mathrm{m}^{-1}} \cdot \class{m-sig}{\mathrm{s}^{-2}}$$ | $$(\class{m-src}{1}, \class{m-flt}{-1}, \class{m-sig}{-2})$$ |

### 2.3 Dimensions are coordinates

Every mechanical quantity is a product $$\class{m-src}{\mathrm{kg}^a} \, \class{m-flt}{\mathrm{m}^b} \, \class{m-sig}{\mathrm{s}^c}$$, so it is a point $$(\class{m-src}{a}, \class{m-flt}{b}, \class{m-sig}{c})$$. Multiplying two quantities **adds** their points, dividing subtracts them. It is the arithmetic you know from embeddings, with exponents that are exact instead of learned.

Search, filter by number of units, or press Surprise me. Up to three units draw in 3D; more, on seven axes.

<div id="dim-space">The interactive view needs JavaScript.</div>
<script src="{{ '/assets/js/dimension-data.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/dimension-space.js' | relative_url }}" defer></script>

Two features can be added or compared only if they are the **same point**. A dimensionless group sits at the origin, the dashed ring of the chart.

---

## 3. Finding features

Feature search means generating many candidate formulas and keeping the ones that predict. Without a rule, the space is endless. Units are the rule.

### 3.1 Where the search fits

Feature engineering is a core step in the data science pipeline, between raw data preparation and modeling. With energy-related data (sensor readings, simulation outputs, experimental logs), dimensions and SI units keep the features physically meaningful, and the models easier to interpret and to generalise.

| Step | The physics version |
| --- | --- |
| **Unit harmonisation** (before creation)<br>Puts every measurement in one unit system | Convert to SI with a library like Pint |
| **Feature creation**<br>Builds new features from raw data: derived quantities, transformations, interactions | Dimensionless groups by the Buckingham Π theorem (the Reynolds number of a flow), per-unit quantities (specific energy in J/kg, power density in W/m³), Arrhenius terms, $$P = V \cdot I$$, work integrals |
| **Feature transformation**<br>Makes features suitable for a model: scaling, normalisation, encoding | Log transforms for skewed distributions, standardisation or min-max scaling, polynomial features and interactions |
| **Feature selection**<br>Keeps the features that matter and drops redundant ones | Correlation or mutual information, recursive feature elimination (RFE) or LASSO, keeping features that respect conservation laws |
{: .wrap }

Going further: physics-informed neural networks (PINNs) put the constraints inside the training itself.

> Convert to SI units first, then build dimensionless and per‑unit features before scaling; this increases robustness across datasets and operating regimes.
{: .prompt-tip }

### 3.2 Dimensional analysis as a filter

Take what describes one discharge: energy delivered $$E$$, capacity $$Q$$ (a charge), nominal voltage $$V$$, current $$I$$ and internal resistance $$R$$. Write each as powers of kg, m, s and A. A product of variables is dimensionless when those powers add to zero, which is the null space of the table:

$$
D = \begin{array}{c|ccccc}
  & E & Q & V & I & R \\ \hline
  \class{m-src}{\mathrm{kg}} & \class{m-src}{1} & \class{m-src}{0} & \class{m-src}{1} & \class{m-src}{0} & \class{m-src}{1} \\
  \class{m-flt}{\mathrm{m}} & \class{m-flt}{2} & \class{m-flt}{0} & \class{m-flt}{2} & \class{m-flt}{0} & \class{m-flt}{2} \\
  \class{m-sig}{\mathrm{s}} & \class{m-sig}{-2} & \class{m-sig}{1} & \class{m-sig}{-3} & \class{m-sig}{0} & \class{m-sig}{-3} \\
  \class{m-cur}{\mathrm{A}} & \class{m-cur}{0} & \class{m-cur}{1} & \class{m-cur}{-1} & \class{m-cur}{1} & \class{m-cur}{-2} \\
\end{array}
$$

The $$\class{m-flt}{\mathrm{m}}$$ row is twice the $$\class{m-src}{\mathrm{kg}}$$ row, so one of the two adds no constraint.

```python
from sympy import Matrix

#             E   Q   V   I   R
D = Matrix([[ 1,  0,  1,  0,  1],   # kg
            [ 2,  0,  2,  0,  2],   # m
            [-2,  1, -3,  0, -3],   # s
            [ 0,  1, -1,  1, -2]])  # A

D.rank()        # 3
D.nullspace()   # two vectors
```

The vectors returned mix the two groups, so we pick the readable pair. Mass and length always appear together here, so the rank is 3, and 5 variables give $$5 - 3 = 2$$ independent groups (the Buckingham Π theorem):

$$\Pi_1 = \frac{\class{m-sig}{E}}{\class{m-flt}{Q V}} \quad \text{(energy delivered)}$$

$$\Pi_2 = \frac{\class{m-src}{I R}}{V} \quad \text{(voltage lost)}$$

So, for cells of one chemistry, with the same voltage-curve shape and cut-off, there is a function $$\Pi_1 = f(\Pi_2)$$: one input where there were four.

### 3.3 What that does to the data

![160 simulated cells in raw units and in the two dimensionless groups](/assets/img/graphics/post_13/dark/collapse.webp){: .dark }
![160 simulated cells in raw units and in the two dimensionless groups](/assets/img/graphics/post_13/light/collapse.webp){: .light }

On the left, 160 simulated cells of 0.5 to 5 Ah: a cloud. On the right, the same cells in the two groups: one curve. The thickness left is the 1 % measurement noise.

### 3.4 When the material matters

Units say which variables can combine, not how a material behaves. Take a parallel-plate capacitor of area $$A$$ and gap $$d$$:

$$E = \tfrac{1}{2} \, \class{m-res}{\varepsilon_r} \, \varepsilon_0 \frac{A}{d} V^2 \quad \Rightarrow \quad \frac{E \, d}{\varepsilon_0 A V^2} = \frac{\class{m-res}{\varepsilon_r}}{2}$$

The <span class="m-res">relative permittivity</span> $$\class{m-res}{\varepsilon_r}$$ belongs to the dielectric and has no unit. A unit filter accepts it anywhere, so only physics or data can say where it goes.

Batteries do the same. Two chemistries have open-circuit voltage curves of different shapes:

![Open-circuit voltage of two battery chemistries, and their cells in the two dimensionless groups](/assets/img/graphics/post_13/dark/materials.webp){: .dark }
![Open-circuit voltage of two battery chemistries, and their cells in the two dimensionless groups](/assets/img/graphics/post_13/light/materials.webp){: .light }

One $$\Pi_1 = f(\Pi_2)$$ per material. So record which material each row comes from, use it as a category or add measured properties, and hold a material out if production will bring a new one. A "material constant" also often varies: permittivity can change with temperature and frequency.

### 3.5 The search loop

1. **Generate** candidates: products, ratios and powers of the SI columns.
2. **Filter**: drop those with inconsistent units, and duplicates (a feature and its inverse).
3. **Score** with cross-validation grouped by cell, so that no cell is in both train and test.
4. **Stress**: keep what survives a test on an operating regime the training never saw.

```python
from itertools import product

base = {"V": V, "I": I, "R": R, "Q": Q}          # SI columns
units = {"V": (1, 2, -3, -1), "I": (0, 0, 0, 1),  # kg, m, s, A
         "R": (1, 2, -3, -2), "Q": (0, 0, 1, 1)}

candidates = {}
for powers in product([-1, 0, 1], repeat=len(base)):
    total = [sum(p * u[i] for p, u in zip(powers, units.values())) for i in range(4)]
    first = next((p for p in powers if p), 0)
    if total == [0, 0, 0, 0] and first > 0:       # dimensionless, not its own inverse
        name = " ".join(f"{k}^{p}" for k, p in zip(base, powers) if p)
        candidates[name] = np.prod([x ** p for x, p in zip(base.values(), powers)], axis=0)
# 81 products, one survivor: V / (I R), the inverse of Π2
```

### 3.6 Tools that search for you

- **PySR** (symbolic regression) accepts `X_units` and `y_units` and penalises formulas whose units do not match.
- **AI Feynman** uses dimensional analysis first, to reduce the number of inputs before fitting.
- When you do not know which groups matter, **dimensionless learning** methods fit the exponents of the groups from data.

---

## 4. Testing features

### 4.1 Does it extrapolate

Same learner (least squares on a quadratic in the features), 300 training cells of 1 to 3 Ah losing 1 to 9 % of their voltage, three feature sets. All cells are simulated.

![Error of three feature sets inside and outside the training range](/assets/img/graphics/post_13/dark/extrapolation.webp){: .dark }
![Error of three feature sets inside and outside the training range](/assets/img/graphics/post_13/light/extrapolation.webp){: .light }

- **Inside the training range** all three are below 1 %. A test from the same distribution cannot tell them apart.
- **Cells five times larger**: the <span class="m-src">raw columns</span> miss by 22 %. The <span class="m-wgt">logs</span> and the <span class="m-flt">group</span> hold, because energy scales exactly with $$Q$$.
- **Losses never seen**: the <span class="m-src">raw columns</span> miss by 6 %, their <span class="m-wgt">logs</span> by 15 %, the <span class="m-flt">group</span> by 0.8 %. Here the logs do worse than no transform.

> The group also extrapolates on the last test because $$\Pi_1$$ is close to a straight line in $$\Pi_2$$ there. That is luck of this system, not a theorem: dimensional analysis says which variables $$f$$ depends on, not what $$f$$ looks like outside your data. And it only knows the variables you listed. Add temperature and the collapse breaks until temperature gets a group, built with a reference temperature or another property.
{: .prompt-warning }

### 4.2 A physics-informed importance score

Ordinary feature importance asks: does this feature help predict, on data like the training data? Add two physical questions. Is it free of units? Leaving out features with a unit is a choice of this score, not a law. Does it still help when the scale of the system changes? One simple way to write it:

$$\text{score} = \underbrace{\mathbb{1}[\text{no unit}]}_{\text{dimensions}} \times \sqrt{ G_{\text{in}} \times G_{\text{out}} }, \qquad G = \max\left(0, \; 1 - \frac{\text{error with the feature}}{\text{error predicting the mean}}\right)$$

$$G_{\text{in}}$$ is measured on new cells from the training range, $$G_{\text{out}}$$ on packs of ten cells in series, where volts and ohms are ten times larger. The product under the root is small as soon as one of the two is small. In the figure, each dashed line joins points of equal score, and top right is best.

![Gain inside the training range, gain on ten-cell packs and combined score of six features](/assets/img/graphics/post_13/dark/importance.webp){: .dark }
![Gain inside the training range, gain on ten-cell packs and combined score of six features](/assets/img/graphics/post_13/light/importance.webp){: .light }

$$I R$$ is almost as good as $$I R / V$$ inside the range, 0.81 against 0.84, and worth nothing on packs: it is in volts, and the volts changed. The random ratio has no unit and still scores zero, so the unit check alone proves nothing. This score is a choice made for this post, not a standard metric.

In code, with one feature at a time and a quadratic as the small model:

```python
def gain(feature, train, test, y_train, y_test):
    w = np.polyfit(feature(train), y_train, 2)
    error = np.mean(np.abs(np.polyval(w, feature(test)) - y_test))
    baseline = np.mean(np.abs(y_train.mean() - y_test))
    return max(0.0, 1 - error / baseline)

def score(feature, has_unit, train, inside, outside):
    g_in = gain(feature, train.X, inside.X, train.y, inside.y)
    g_out = gain(feature, train.X, outside.X, train.y, outside.y)
    return 0.0 if has_unit else (g_in * g_out) ** 0.5
```

$$I / Q$$, the discharge rate, scores zero only because this simulation draws the loss independently of the rate. In a real cell the two can be linked.

Build `outside` from the change of scale you expect in production.

---

## 5. Practical Example: Battery Discharge Modeling

On one simulated cell:

![The battery example in four stages: sensor signals, power and its area, discharge curves over the cell's life, one feature value per cycle](/assets/img/graphics/post_13/dark/battery-pipeline.webp){: .dark }
![The battery example in four stages: sensor signals, power and its area, discharge curves over the cell's life, one feature value per cycle](/assets/img/graphics/post_13/light/battery-pipeline.webp){: .light }

### 5.1 Problem Context
Predict remaining useful life (RUL) of a lithium-ion battery from discharge cycle data. Raw sensor data: voltage, current, temperature.

**Raw Data Sample**: Time (min), voltage (V), current (A), temperature (°C) at each time point of each discharge.

**Problem**: Mixed units, no physical relationships captured. And a RUL model needs one row per **cycle**, not one per time point: capacity, energy, internal resistance and mean temperature of that discharge.

### 5.2 Unit Harmonization (SI Conversion)

Convert all measurements to SI units:

$$
t[\mathrm{s}] = t[\mathrm{min}] \times 60, \quad T[\mathrm{K}] = T[^\circ\mathrm{C}] + 273.15
$$

**Use Pint or similar library** to enforce consistency across dataset.

> Avoid mixing units (e.g., J and kWh) in training; normalize consistently and document unit provenance for every feature.
{: .prompt-warning }

### 5.3 Feature Creation (Physics-Derived)

#### Instantaneous Power

$$
\class{m-sig}{P = V \cdot I} \quad [\mathrm{W}] = \class{m-src}{\mathrm{kg}} \cdot \class{m-flt}{\mathrm{m}^2} \cdot \class{m-sig}{\mathrm{s}^{-3}}
$$

The definition of electrical power. Captures energy flow rate.

#### Internal Resistance

$$
R_{\text{int}} = \frac{\mathrm{OCV} - V}{I} \quad \text{or} \quad R_{\text{int}} = \left\lvert\frac{\Delta V}{\Delta I}\right\rvert \text{ at a current step} \quad [\Omega]
$$

Key degradation indicator—increases as battery ages. The simple ratio $$V/I$$ is something else: the resistance of the load, which falls as the voltage falls.

#### Cumulative Energy (Numerical Integration)

$$
\class{m-sig}{E(t) = \int_0^t P(\tau) \, d\tau} \quad [\mathrm{J}]
$$

Trapezoid rule for discrete data:

```python
# Cumulative energy via trapezoid integration
energy_j = np.zeros(len(time_s))
for i in range(1, len(energy_j)):
    dt = time_s[i] - time_s[i-1]
    p_avg = (power_w[i] + power_w[i-1]) / 2
    energy_j[i] = energy_j[i-1] + p_avg * dt
```

The value at the end of the cycle is the energy the cell can deliver at that age.

#### Dimensionless Features

$$
\frac{V(t)}{V_{\text{nom}}}, \qquad \Pi_1 = \frac{\class{m-sig}{E}}{\class{m-flt}{Q V_{\text{nom}}}}, \qquad \Pi_2 = \frac{\class{m-src}{I R_{\text{int}}}}{V_{\text{nom}}}
$$

$$V/V_{\text{nom}}$$ tracks the charge *within* one discharge. $$\Pi_1$$ and $$\Pi_2$$, one value per cycle, track the health *across* discharges.

#### Per-Unit Features (Specific Power)

$$
P_{\text{specific}} = \frac{P}{m} \quad [\mathrm{W/kg}] = \class{m-flt}{\mathrm{m}^2} \cdot \class{m-sig}{\mathrm{s}^{-3}}
$$

Normalizes by cell mass. Enables comparison across designs.

#### Arrhenius Rate Factor (Thermal Effects)

$$
k(T) = A \exp\left(-\frac{E_a}{R_g T}\right)
$$

Models temperature-dependent degradation ($$E_a \approx 50$$ kJ/mol for Li-ion). Here $$R_g$$ is the gas constant.

```python
# Arrhenius degradation rate, relative to 25 °C (no unit)
R_gas = 8.314  # J/(mol·K)
E_a = 50000  # J/mol
arrhenius = np.exp(-E_a / R_gas * (1 / temp_k - 1 / 298.15))
```

### 5.4 Feature Transformation

- **Standardization** $$z = (x - \mu)/\sigma$$, applied **after** creating physical features, on training data only.
- **Log transform** $$\log(E / E_{\text{nom}})$$ for skewed energy distributions. Divide first: the logarithm of a quantity with a unit depends on the unit.

### 5.5 Exploratory Data Analysis (EDA)

#### Dimensional consistency check

```python
# Check units programmatically
assert power_w.units == 'watt'
assert resistance_ohm.units == 'ohm'
assert energy_j.units == 'joule'
```

#### Univariate analysis

Plot  histograms for each feature and check range, mean, standard deviation, skewness, kurtosis.
- `power_w`: Check for outliers (sensor errors)
- `resistance_ohm`: Expect gradual increase over cycles
- `temp_k`: Verify physical range (273–373 K typical)

Flag non-physical values (negative resistance, temp > 400 K).

#### Temporal evolution

During a constant-current discharge:

- **Power** decreases, because voltage does
- **Energy accumulation** increases monotonically

```python
# Sanity check while discharging
assert all(np.diff(energy_j) >= 0), "Energy delivered cannot decrease"
```

#### Bivariate relationships

Across cycles:

- $$R_{\text{int}}$$ rises while delivered energy falls (degradation signature)
- The degradation rate against temperature follows the Arrhenius shape
- High $$\lvert r\rvert$$ between `power_w` and `specific_power` (expected—linear scaling)

```python
# Dimensionless features, one value per cycle
pi_1 = energy_j_end / (capacity_c * v_nom)
pi_2 = current_a * r_int / v_nom
```

Plot $$\Pi_1$$ against $$\Pi_2$$ coloured by cycle number: ageing should appear as a path, and outliers as points off it.

#### Outlier detection (physics-informed)

Flag  measurements violating conservation laws:
- $$P > V_{\max} \cdot I_{\max}$$ (power exceeds theoretical limit)
- $$\Delta E < 0$$ during discharge
- $$R_{\text{int}} < 0$$ (non-physical resistance)

Use Isolation Forest or LOF on dimensionless features for robustness.

#### Feature importance (pre-modeling)

```python
from sklearn.feature_selection import mutual_info_regression
mi_scores = mutual_info_regression(X, y)
```

### 5.6 Feature Selection (Physics-Informed)

- Keep what moves with RUL: `pi_1` (↓ as the cell ages), `r_ratio` (↑), cumulative throughput energy divided by $$E_{\text{nom}}$$
- Drop redundant features: `power_w` and `specific_power` carry the same information, and both have a unit

```python
features = [            # one row per cycle
    'pi_1',             # fraction of energy delivered
    'pi_2',             # fraction of voltage lost
    'r_ratio',          # R_int / R_int of the first cycle (degradation)
    'log_energy',       # log(E / E_nom)
    'arrhenius',        # k(T) / k(298 K), temperature-adjusted rate
]
```

Every feature in the list has no unit, as the score of section 4.2 requires: the resistance is divided by its first value and the rate by its value at 298 K. Then measure the gain of each on a held-out change of scale, and drop what only works inside the training range.

Train with any suited regressor model, and split by cell.

---

## 6. What real data says

The area between two discharge curves is an energy: what the cell has lost.

![Discharge curves of a new and an aged cell and the energy lost between them](/assets/img/graphics/post_13/dark/ageing-area.webp){: .dark }
![Discharge curves of a new and an aged cell and the energy lost between them](/assets/img/graphics/post_13/light/ageing-area.webp){: .light }

This is also the idea behind a well-known result. Severson et al. ([Nature Energy, 2019](https://doi.org/10.1038/s41560-019-0356-8)) cycled 124 commercial lithium iron phosphate cells, with lives from 150 to 2,300 cycles, and compared the discharge curves of early cycles, read as charge against voltage: $$\Delta Q(V) = Q_{100}(V) - Q_{10}(V)$$. The integral of this difference is the change in energy dissipation between the two cycles (at constant current), and its **variance** says how unevenly that change spreads across voltages. One feature, the logarithm of that variance, already predicts cycle life with about 15 % error on their first test set and 11 % on their second. Their best models reach 9.1 % from the first 100 cycles, when capacity has hardly moved.

---

## Key Takeaways

✅ **Start with SI units** → Dimensional consistency  
✅ **Build around energy** → Conserved, common to all forms, and a balance that exposes faults  
✅ **Search with units as the filter** → Fewer candidates, fewer inputs  
✅ **Test out of range** → A same-distribution test cannot separate good features from lucky ones  
✅ **Transform after creation** → Preserve physical meaning before scaling  
✅ **Perform thorough EDA** → Validate conservation laws before modeling
