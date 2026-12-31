---
title: The 7 big time series fundamentals and operations
description:
date: 2025-08-13
categories:
  - Machine Learning
tags:
  - Machine
  - Learning
  - Time Series
  - Autocorrelation
math: true
mermaid: true
image:
  path: /assets/img/panels/panel11@4x.webp
audio: /assets/audio/big-time-series-fundamentals.mp3
listen_summary: "An 11-minute talk, not the article itself"
---

# Introduction
{: #introduction }

Watching a single number move through time is an old habit. Astronomers did it with star positions long before anyone called it a field; economists picked it up in the 1920s to make sense of business cycles. In 1960 the Kalman filter handed engineers a way to track a moving object through noisy readings. A decade later Box and Jenkins pulled the statistical side together into ARIMA, and forecasting finally had a working grammar. None of that got retired when neural networks arrived. Whether you're forecasting demand, cleaning sensor data, or reading a financial market, the seven ideas below still decide whether your model holds up — laid out roughly in the order you'd meet them.

---

## Before we start: a shared vocabulary

Everything below starts from the same object: a column of numbers recorded in order — daily sales, a river read each morning, a stock's closing price. In mathematics a *series* usually means a sum — a sequence of terms added together — but here we take the plainer thing its Latin root *serere*, to bind in a row, points at: just the ordered sequence itself, one value after another. That order is the whole point. The numbers carry meaning only because of where they sit in line, and shuffling them erases the one thing that lets the past say anything about the future.

Look closely and a series usually splits into a few parts. There's the *level* it sits around, a *trend* pulling it slowly up or down, and *seasonality* — a pattern that repeats on a fixed period, like sales climbing every December. Those three you can learn and carry forward. What's left over is *noise*: the irregular part with no pattern to it, uncorrelated from one step to the next. Noise can't be forecast, and accepting that early is what stops you from chasing it.

Some series are almost all noise. In a *random walk*, each value is just the one before it plus a random step, so it drifts along with nothing pulling it back to a fixed level — the way stock prices move, or a speck of pollen jostled in water. When a series has no anchor like that, the best forecast is usually the plainest one: tomorrow equals today.

Two last words hold the rest together. A *lag* is simply an earlier value — yesterday's, or last season's — and nearly every method works by reaching back to one. Whether that's safe comes down to *stationarity*: from the Latin *stare*, to stand, it describes a series that stands still in its behavior, keeping the same average, spread, and correlations from one stretch to the next. When that holds, the past is a fair guide to the future. When it doesn't, most of the work is making it hold — which is where the next section begins.

---

## 0. Heuristic Models (Baseline and Simple Methods)

Start simpler than you think you need to. The heuristic methods — naive forecasts, seasonal naive, moving averages, exponential smoothing — are cheap to run, and they lose to fancier models far less often than you'd expect. Think of them as the bar everything else has to clear.

![Heuristic Models Dark Mode](../assets/img/graphics/post_11/dark/img0_heuristic.webp){: .dark }
![Heuristic Models Light Mode](../assets/img/graphics/post_11/light/img0_heuristic.webp){: .light }
_Figure 0.0: Boxplot-based group analysis (left) and time series with reference thresholds (right) for rule-based forecasting_

### 0.1 Rule-Based (EDA-driven)

The idea here is to forecast by eye, before fitting anything: read the plots, find the summary of the past that looks most stable, and just extend it forward. That is all *EDA-driven* means. It works best on friendly data — rows that fall into a few discrete groups, say by weekday, store, or product, where the numbers inside a group don't swing much. Draw a boxplot per group and see what holds still. If a group's median barely moves over time, forecast that median. If the recent average is steadier, forecast the moving mean. If the values track the calendar, repeat the matching point from last season. In other words, the forecast is whichever of these summaries is most stable for that group:

$$
\hat{y}_t = \begin{cases}
m_g & \text{if median stable} \\
\frac{1}{k}\sum_{i=1}^k y_{t-i} & \text{if recent mean stable} \\
y_{t-s} & \text{if seasonal lag robust} \\
y_{t-1} & \text{fallback}
\end{cases}
$$

where $m_g = \mathrm{median}\{y_j : j \in g\}$.

This works as long as every group keeps behaving the way it always has — but notice the limit: it only knows groups it has already seen. Show it a new one and there's no rule to reach for. So we switch strategy. Instead of asking which group a point belongs to, we treat the series as the output of a process with randomness built in and forecast from its own recent values. That is what *stochastic* means, and everything below is a version of that one idea — starting with the simplest.

### 0.2 Naive Model
{: #naive-model }

It doesn't get simpler than this: tomorrow will look like today.

$$\hat{y}_{t+1} = y_t$$

Fine for a random walk. Add seasonality and it falls apart: today and tomorrow sit at different points in the seasonal cycle, so copying today drags that mismatch along. That's the first term of the error $e_{t+1}^{\text{Naive}} = (s_{t+1}-s_t)+(\epsilon_{t+1}-\epsilon_t)$ — a seasonal offset that doesn't average away — sitting on top of ordinary noise.

### 0.3 Seasonal Naive
{: #seasonal-naive }

So reach back a full season and reuse that value instead:

$$\hat{y}_{t+h} = y_{t+h-s}$$

The seasonal bias disappears, but you pay for it in variance. Your forecast is now a single observation from a season back, so its own noise rides along with the target's — two independent shocks instead of one, which pushes the variance to $\mathrm{Var}(e_{t+1}^{\text{SN}}) = 2\sigma^2$ and makes the forecasts jumpy.

### 0.4 Moving Average
{: #moving-average }

Average the last $k$ points and the noise settles down:

$$\hat{y}_{t+1} = \frac{1}{k}\sum_{i=0}^{k-1} y_{t-i}$$

Variance falls to $\sigma^2/k$. The catch surfaces under a linear trend $y_t = a + bt + \epsilon_t$: an average is always looking backward, so it lags, and you inherit a bias of $b \cdot \frac{k+1}{2}$.

<!-- markdownlint-capture -->
<!-- markdownlint-disable -->

> **Tip:**
> With seasonality, use seasonal smoothing (e.g., average each month across years) to avoid blurring the seasonal pattern.
{: .prompt-info }

<!-- markdownlint-restore -->

### 0.5 Simple Exponential Smoothing (SES)
{: #simple-exponential-smoothing-ses }

Weight recent observations more than old ones:

$$ \hat{l}_t = \alpha y_t + (1 - \alpha) \hat{l}_{t-1}, $$

$$ \hat{y}_{t+1}^{\text{SES}} = \hat{l}_t, $$

with $0 < \alpha < 1$. Crank $\alpha$ up and it chases the latest value; keep it low and it smooths hard. Push SES past one step ahead, though, and the forecast goes flat:

$$ \hat{y}_{t+h}^{\text{SES}} = \hat{y}_{t+1}, $$

which leaves you with a horizon-$h$ bias the moment there's a trend:

$$ \mathbb{E}[\hat{y}_{t+h}^{\text{SES}} - y_{t+h}] \approx -b \left( h + \frac{1 - \alpha}{\alpha} \right), $$

where $b$ is the trend slope.

### 0.6 Holt (Linear Trend)

Give the level $L_t$ a companion — a trend term $T_t$:

$$
\begin{aligned}
L_t &= \alpha y_t + (1-\alpha)(L_{t-1}+T_{t-1}) \\
T_t &= \beta(L_t-L_{t-1})+(1-\beta)T_{t-1} \\
\hat{y}_{t+h} &= L_t + hT_t
\end{aligned}
$$

Now the forecast climbs along slope $T_t$ and the trend bias is gone. Seasonality, though, is still sitting in the residuals waiting for you.

> **Option:** Use damped trend by multiplying $T_t$ by $\phi^h$ where $0<\phi<1$ when long-run growth shouldn't explode.
{: .prompt-info }

### 0.7 Holt–Winters

Handle level, trend, and season all at once. The additive form:

$$
\begin{aligned}
L_t &= \alpha(y_t - S_{t-s})+(1-\alpha)(L_{t-1}+T_{t-1}) \\
T_t &= \beta(L_t-L_{t-1})+(1-\beta)T_{t-1} \\
S_t &= \gamma(y_t-L_t)+(1-\gamma)S_{t-s} \\
\hat{y}_{t+h} &= L_t + hT_t + S_{t+h-s}
\end{aligned}
$$

The multiplicative form swaps that last sum for a product, $\hat{y}_{t+h} = (L_t + hT_t)\times S_{t+h-s}$. Pick additive when the seasonal swing stays the same size, multiplicative when it grows with the level. Work through these and you've quietly learned what a time series is made of — level, trend, season — plus a set of benchmarks anything more elaborate has to beat.

**When they fail**

- Multiple seasonal patterns (daily + weekly + yearly)
- External regressors needed (promotions, holidays, weather)
- Structural breaks or regime changes
- Non-stationary variance requiring transformations beyond log/sqrt

---

## 1. Stationarity and Non-Stationarity

A stationary series keeps its mean, variance, and autocovariance steady over time. Most forecasting methods quietly assume you've handed them one — which is why differencing, detrending, and the usual transformations are worth keeping at your fingertips.

![Stationnarity Illustration Dark Mode](../assets/img/graphics/post_11/dark/img1_stationnarity.webp){: .dark }
![Stationnarity Illustration Light Mode](../assets/img/graphics/post_11/light/img1_stationnarity.webp){: .light }
_Figure 1.0 : Random walk vs Stationnary series Illustration_

### 1.1 Weak Stationarity

Weak stationarity asks for three things:

- $E[X_t] = \mu$ for all $t$ (constant mean)
- $\text{Var}(X_t) = \sigma^2$ for all $t$ (constant variance)
- $\text{Cov}(X_t, X_{t+h}) = \gamma(h)$ depends only on lag $h$, not on $t$

Take the random walk $X_t = X_{t-1} + \epsilon_t$ with $\epsilon_t \sim \text{WN}(0, \sigma^2)$. Its variance keeps growing, $\text{Var}(X_t) = t\sigma^2 \to \infty$ — non-stationary, plainly.

Difference it once, though, and $\nabla X_t = X_t - X_{t-1} = \epsilon_t$ is stationary again. That's the whole trick behind differencing: it turns an integrated process $I(d)$ into a stationary one.

The test for this, Augmented Dickey-Fuller, is in section 2.7.

> **Key insight:** Always test for stationarity before modeling. If non-stationary, apply differencing or transformations until you achieve stationarity.

---

## 2. Autocorrelation and Partial Autocorrelation

### 2.1 What is Autocorrelation?

**Autocorrelation** (serial correlation) measures how a series lines up with a delayed copy of itself. It's temporal dependence made concrete — how much the past actually tells you about the future.

![Stationnarity Illustration Dark Mode](../assets/img/graphics/post_11/dark/img2_autocorrelation.webp){: .dark }
![Stationnarity Illustration Light Mode](../assets/img/graphics/post_11/light/img2_autocorrelation.webp){: .light }
_Figure 2.0 : Simple Autocorrelation Illustration_

#### Autocorrelation at lag $h$

$$\rho(h) = \frac{\gamma(h)}{\gamma(0)} = \frac{\text{Cov}(X_t, X_{t+h})}{\text{Var}(X_t)} = \frac{E[(X_t - \mu)(X_{t+h} - \mu)]}{\sigma^2}$$

**Properties:**

- $\rho(0) = 1$ (perfect self-correlation)
- $-1 \leq \rho(h) \leq 1$ (bounded by correlation coefficient limits)
- $\rho(h) = \rho(-h)$ (symmetric in stationary processes)

When $\lvert\rho(h)\rvert$ sits near 1, the series is smooth and predictable — the past pulls hard on the present.

Near 0, values drift apart into something close to white noise, where forecasting stops meaning much.

### 2.2 Understanding Lags

A **lag** is a temporal displacement operator. For a time series $\{X_1, X_2, \ldots, X_T\}$, the lag-$h$ operator $L^h$ yields $L^h X_t = X_{t-h}$.

#### Informative lags

A lag earns its place when it clears a few bars:

**Statistical significance:** The autocorrelation $\hat{\rho}(h)$ exceeds the $95\%$ confidence bounds $\pm 1.96/\sqrt{T}$, indicating correlation beyond random chance.

**Domain alignment:** Lags correspond to known periodicities—lag 7 for daily data with weekly patterns, lag 12 for monthly data with annual seasonality, lag 24 for hourly data with daily cycles.

**Causal plausibility:** The relationship has mechanistic justification—yesterday's temperature influences today's through atmospheric inertia, last quarter's sales inform current planning.

**Parsimony:** Including lags beyond those capturing essential dynamics risks overfitting. Balance explanatory power against model complexity.

Lags that fail these tests only add parameters. A lag $$h$$ also needs at least $$T - h$$ observations, so keep $$h < T/10$$.

### 2.3 ACF vs PACF: The Key Difference

Both tools expose temporal dependence, but from different angles. The **ACF (Autocorrelation Function)** measures the correlation between a value and each of its lags. The **PACF (Partial Autocorrelation Function)** strips out the indirect paths and shows only the direct link.

![ACF Dark Mode](../assets/img/graphics/post_11/dark/imgx_autocorrelation_function.webp){: .dark }
![ACF Light Mode](../assets/img/graphics/post_11/light/imgx_autocorrelation_function.webp){: .light }
_Figure 2.1: ACF plots showing exponential decay patterns, confidence bounds, and interpretation for AR processes, random walks, and white noise_

#### Partial Autocorrelation Function

**Partial autocorrelation** $\phi_{hh}$ measures correlation between $X_t$ and $X_{t+h}$ after removing the linear dependence on intermediate lags $X_{t+1}, \ldots, X_{t+h-1}$. This isolates the unique, direct contribution of lag $h$ beyond what's already explained by shorter lags.

![PACF Dark Mode](../assets/img/graphics/post_11/dark/imgx_partial_autocorrelation_function.webp){: .dark }
![PACF Light Mode](../assets/img/graphics/post_11/light/imgx_partial_autocorrelation_function.webp){: .light }
_Figure 2.2: PACF plots showing sharp cutoffs for AR processes, with comparison between white noise and random walk behavior_

### 2.4 Pattern Recognition: Model Selection Guide

The two plots tell you the model order if you read them together. For an **AR(p)** process the PACF cuts off sharply after lag $p$ (that is, $\phi_{hh} = 0$ for $h > p$), while the ACF trails off exponentially or in damped sinusoids. For an **MA(q)** process the picture flips: the ACF cuts off after lag $q$ and the PACF is the one that decays. That mirror image is what lets you eyeball the order.

| ACF Pattern           | PACF Pattern               | Process Type       |
| --------------------- | -------------------------- | ------------------ |
| Exponential decay     | Sharp cutoff at lag p      | **AR(p)**          |
| Sharp cutoff at lag q | Exponential decay          | **MA(q)**          |
| Gradual decay         | Gradual decay              | **ARMA(p,q)**      |
| Very slow decay       | Spike at lag 1, then small | **Non-stationary** |
| All within bounds     | All within bounds          | **White noise**    |

### 2.5 Why these patterns emerge

#### AR(p) Process

$$X_t = \phi_1 X_{t-1} + \phi_2 X_{t-2} + \cdots + \phi_p X_{t-p} + \varepsilon_t$$

The **Yule-Walker equations** describe the recursive structure:

$$\rho(h) = \phi_1 \rho(h-1) + \phi_2 \rho(h-2) + \cdots + \phi_p \rho(h-p)$$

That recursion is what gives the ACF its long, exponentially decaying memory. Only the first $p$ lags act on $X_t$ directly, though, so the PACF simply vanishes past lag $p$.

#### MA(q) Process

$$X_t = \varepsilon_t + \theta_1 \varepsilon_{t-1} + \theta_2 \varepsilon_{t-2} + \cdots + \theta_q \varepsilon_{t-q}$$

An MA process has a short memory — exactly $q$ periods. Past lag $q$, $X_t$ and $X_{t+h}$ share no common shock, so $\rho(h) = 0$ for $h > q$. The PACF decays here because writing that finite-memory relationship without the intermediate values takes a messy infinite representation.

### 2.6 The Double-Edged Sword

#### When Autocorrelation Weakens: Classification

Most supervised learning leans on one assumption: observations are independent and identically distributed (i.i.d.). Temporal dependence quietly breaks that, and the damage tends to show up in the same few ways:

**1. Effective sample size reduction:** Correlated observations provide less information than independent ones. The effective degrees of freedom $T_{\text{eff}} < T$ deflates statistical power.

**2. Inflated Type I error rates:** Standard errors underestimate true variability, yielding spuriously significant results and overconfident predictions.

**3. Information leakage in cross-validation:** Random k-fold splitting places temporally adjacent observations in training and test sets, allowing models to exploit short-term autocorrelation that won't generalize to future data.

**4. Overfitting to temporal structure:** Classifiers learn "if previous observation was class A, current observation is class A" rather than discriminative features, failing when temporal patterns shift.

#### Remediation strategies

- **Time series cross-validation:** Strictly respect temporal ordering—train on $t \in [1, T_{\text{train}}]$, validate on $t \in [T_{\text{train}} + \text{gap}, T_{\text{test}}]$. The gap prevents leakage from short-term autocorrelation.

- **Specialized algorithms:** ROCKET (random convolutional kernels), InceptionTime (deep inception networks), and BOSS (bag of symbolic patterns) are designed to handle temporal dependence while maintaining discriminative power.

#### When Autocorrelation Strengthens: Forecasting

Here the same dependence flips from liability to fuel. It's the entire reason a series is predictable at all — strip out the autocorrelation and you're left with white noise, which nothing can forecast.

**1. Lagged predictors:** Past values $X_{t-1}, X_{t-2}, \ldots, X_{t-p}$ become features. The autoregressive structure $X_t = f(X_{t-1}, \ldots, X_{t-p})$ directly exploits autocorrelation.

**2. Efficiency gains:** Properly specified models that capture autocorrelation structure minimize forecast error variance. Ignoring autocorrelation leaves predictable patterns in residuals, sacrificing accuracy.

**3. Temporal aggregation:** Strong autocorrelation enables aggregation—forecasting the sum $\sum_{t=1}^{h} X_t$ often has lower relative error than individual forecasts due to error cancellation.

### 2.7 Essential Statistical Tests

#### 1. Ljung-Box Test

**Null hypothesis:** $H_0: \rho(1) = \rho(2) = \cdots = \rho(h) = 0$ (white noise)

**Test statistic:**

$$Q_{\text{LB}} = T(T+2) \sum_{k=1}^{h} \frac{\hat{\rho}^2(k)}{T-k} \sim \chi^2(h)$$

where $T$ is sample size and $h$ is the maximum lag tested. Rejection of $H_0$ (p-value $< 0.05$) indicates significant autocorrelation structure.

**Application:** Diagnostic for model residuals—properly specified models should yield white noise errors. Also used to test whether differencing or detrending successfully removed autocorrelation.

```python
from statsmodels.stats.diagnostic import acorr_ljungbox

result = acorr_ljungbox(residuals, lags=10)
# p-value < 0.05 → autocorrelation remains (model misspecification)
```

#### 2. Augmented Dickey-Fuller (ADF) Test

**Null hypothesis:** $H_0$: Unit root present (non-stationary)

**Test equation:**

$$\Delta X_t = \alpha + \beta t + \gamma X_{t-1} + \sum_{i=1}^{p}\delta_i \Delta X_{t-i} + \varepsilon_t$$

Tests whether $\gamma = 0$ (unit root) versus $\gamma < 0$ (stationary around trend). Augmentation terms $\Delta X_{t-i}$ control for serial correlation.

**Interpretation:**

- p-value $< 0.05$: Reject $H_0$ → series is stationary
- p-value $> 0.05$: Fail to reject → series is non-stationary, apply differencing

**Critical:** Non-stationary series exhibit spurious correlations and invalidate standard time series models. Always test before modeling.

```python
from statsmodels.tsa.stattools import adfuller

adf_stat, p_value = adfuller(series)[:2]
if p_value > 0.05:
    series = np.diff(series)  # First differencing
```

#### 3. Durbin-Watson Test

**Tests:** First-order autocorrelation in regression residuals

$$\text{DW} = \frac{\sum_{t=2}^{T}(e_t - e_{t-1})^2}{\sum_{t=1}^{T}e_t^2} \approx 2(1 - \hat{\rho}(1))$$

**Decision rule:**

- $\text{DW} \approx 2$: No first-order autocorrelation ($\hat{\rho}(1) \approx 0$)
- $\text{DW} < 2$: Positive autocorrelation (successive errors move together)
- $\text{DW} > 2$: Negative autocorrelation (successive errors alternate)

**Limitation:** Only detects lag-1 autocorrelation; use Ljung-Box or Breusch-Godfrey for higher orders.

```python
from statsmodels.stats.stattools import durbin_watson

dw = durbin_watson(model.resid)
# Ideal: 1.5 < DW < 2.5
```

---

## 3. State Space Models and Kalman Filtering

State space models draw a line between what you measure and the hidden state doing the actual moving. That separation is what lets you model real dynamics while still admitting your measurements are noisy and your knowledge is partial.

![Kalman Filtering Dark Mode](../assets/img/graphics/post_11/dark/imgx_kallmanfiltering.webp){: .dark }
![Kalman Filtering Light Mode](../assets/img/graphics/post_11/light/imgx_kallmanfiltering.webp){: .light }
_Figure 3.0: State space representation showing level and slope components with observation noise, illustrating the Local Linear Trend Model_

### 3.1 The two equations

The whole thing rests on two equations.

**State equation:**

$$\theta_t = F_t \theta_{t-1} + G_t \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q_t)$$

**Observation equation:**

$$X_t = H_t \theta_t + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, R_t)$$

Process noise $$\eta_t$$ lets the hidden state drift on its own, which is how you make room for real-world randomness. Measurement noise $$\epsilon_t$$ covers the fact that you never observe cleanly. Both are taken to be independent and normally distributed.

### 3.2 The Kalman Filter
{: #the-kalman-filter }

The **Kalman Filter** (Kálmán, 1960) walks forward one step at a time, alternating between a guess and a correction. It keeps only the latest estimate and its uncertainty, never the full history — which is what lets it run in real time. Here $$\theta_{t \mid t-1}$$ means the state at time $$t$$ guessed from data up to $$t-1$$, and $$P$$ is the covariance of the error of that guess.

**Prediction:**

$$
\begin{aligned}
\theta_{t \mid t-1} &= F_t \theta_{t-1 \mid t-1} \\
P_{t \mid t-1} &= F_t P_{t-1 \mid t-1} F_t^T + G_t Q_t G_t^T
\end{aligned}
$$

**Update:**

$$
\begin{aligned}
\class{m-wgt}{K_t} &= P_{t \mid t-1} H_t^T (H_t P_{t \mid t-1} H_t^T + R_t)^{-1} \\
\class{m-flt}{\theta_{t \mid t}} &= \class{m-sig}{\theta_{t \mid t-1}} + \class{m-wgt}{K_t}\,(\class{m-src}{X_t} - H_t \class{m-sig}{\theta_{t \mid t-1}}) \\
\class{m-flt}{P_{t \mid t}} &= (I - \class{m-wgt}{K_t} H_t)\, P_{t \mid t-1}
\end{aligned}
$$

In the coloured formulas: blue is the prediction, red the measurement, violet the gain, green the corrected estimate.

The Kalman gain $$K_t$$ decides how far to move the estimate toward the innovation $$X_t - H_t \theta_{t \mid t-1}$$ — the "surprise" in the new observation. For linear Gaussian models the filter is optimal, in the precise sense of minimizing mean squared error.

### 3.3 Example

**Setup:** Track an object with hidden state $$\theta_t = \begin{bmatrix} p_t \\ v_t \end{bmatrix}$$, observing only noisy position.

**Matrices:**

$$
F = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad
H = \begin{bmatrix} 1 & 0 \end{bmatrix}, \quad
Q = \begin{bmatrix} 0.1 & 0 \\ 0 & 0.1 \end{bmatrix}, \quad
R = 2
$$

**Initial:**

$$
\theta_{0 \mid 0} = \begin{bmatrix} 0 \\ 5 \end{bmatrix}, \quad P_{0 \mid 0} = I_2
$$

**Prediction:**

$$
\begin{aligned}
\theta_{1 \mid 0} &= F \theta_{0 \mid 0} = \begin{bmatrix} 5 \\ 5 \end{bmatrix} \\
P_{1 \mid 0} &= F P_{0 \mid 0} F^T + Q = \begin{bmatrix} 2.1 & 1 \\ 1 & 1.1 \end{bmatrix}
\end{aligned}
$$

**Update** (observation $$X_1 = 4.8$$):

$$
\begin{aligned}
K_1 &= \frac{1}{2.1 + 2}\begin{bmatrix} 2.1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0.51 \\ 0.24 \end{bmatrix} \\
\theta_{1 \mid 1} &= \begin{bmatrix} 5 \\ 5 \end{bmatrix} + \begin{bmatrix} 0.51 \\ 0.24 \end{bmatrix}(4.8 - 5) = \begin{bmatrix} 4.90 \\ 4.95 \end{bmatrix} \\
P_{1 \mid 1} &= \begin{bmatrix} 1.02 & 0.49 \\ 0.49 & 0.86 \end{bmatrix}
\end{aligned}
$$

**Interpretation:** Predicted position = 5, observed 4.8. The filter corrects both position and velocity using the Kalman gain, which balances prediction uncertainty against measurement noise. The velocity was never measured: it moves because its error is correlated with the error on the position (the 1 outside the diagonal).

### 3.4 Where the gain comes from

Take the position alone. You hold two noisy opinions about the same number: the prediction, $$\theta \sim \mathcal{N}(m, P)$$, and the measurement, $$z = \theta + \epsilon$$ with $$\epsilon \sim \mathcal{N}(0, R)$$. Bayes' rule multiplies the two densities. The product of two Gaussians is Gaussian, and completing the square in the exponent gives:

$$\frac{1}{P'} = \frac{1}{P} + \frac{1}{R}, \qquad \hat{\theta} = \class{m-sig}{m} + \class{m-wgt}{K}\,(\class{m-src}{z} - \class{m-sig}{m}), \qquad \class{m-wgt}{K} = \frac{P}{P + R}$$

Precisions (one over variance) add. So the estimate is always narrower than both of its sources, and it sits closer to the one you trust more.

![Prediction and measurement fused into a narrower estimate](../assets/img/graphics/post_11/dark/kalman-fusion.webp){: .dark }
![Prediction and measurement fused into a narrower estimate](../assets/img/graphics/post_11/light/kalman-fusion.webp){: .light }

### 3.5 The same gain with matrices

With several state variables, ask which $$K$$ makes the error after the update as small as possible. For any $$K$$ the error covariance is

$$P(K) = (I - KH)\,P\,(I - KH)^T + K R K^T$$

The first term is what remains of the prediction error, the second is the measurement noise you let in. Minimize the total variance, $$\operatorname{tr} P(K)$$, by setting its derivative to zero:

$$-2\,(I - KH)\,P H^T + 2 K R = 0 \quad\Longrightarrow\quad K = P H^T (H P H^T + R)^{-1}$$

That is the gain of section 3.2. It needs no Gaussian assumption to be the best *linear* correction; with Gaussian noise it is the best correction of any kind.

### 3.6 What happens over many steps

![Error of measurements and Kalman estimate, and the gain settling](../assets/img/graphics/post_11/dark/kalman-track.webp){: .dark }
![Error of measurements and Kalman estimate, and the gain settling](../assets/img/graphics/post_11/light/kalman-track.webp){: .light }

Forty steps of the example, simulated. The raw measurements (red) miss the truth by 1.39 on average (root mean square), the filtered position (green) by 1.03. The gain moves for a few steps, then stays put: $$P$$ and $$K$$ never use the observed values, only $$F$$, $$H$$, $$Q$$ and $$R$$. You can compute the whole gain sequence before collecting any data.

### 3.7 The filter and exponential smoothing

Take the simplest state space model, a level that walks and is observed through noise:

$$\theta_t = \theta_{t-1} + \eta_t, \qquad X_t = \theta_t + \epsilon_t$$

Once settled, the predicted variance $$P$$ is the same before and after one full cycle of update then prediction:

$$P = \frac{P R}{P + R} + Q \quad\Longrightarrow\quad P = \frac{Q + \sqrt{Q^2 + 4QR}}{2}, \qquad K = \frac{P}{P + R}$$

and the update reads $$\hat{\theta}_t = K X_t + (1 - K)\,\hat{\theta}_{t-1}$$. That is simple exponential smoothing from section 0.5, with $$\alpha = K$$. The smoothing weight you tuned by hand is a ratio of noises: large $$Q/R$$ gives a large $$\alpha$$.

When $$F$$ or $$H$$ is not linear, the same predict and correct loop continues as the extended or unscented Kalman filter, and without the Gaussian assumption as a particle filter.

---

## 4. Spectral Analysis and Frequency Domain Methods

Most of the time you work in the time domain. Spectral analysis flips the view: with Fourier transforms and periodograms it moves the data into the frequency domain, where cycles, seasonal components, and buried periodicities that hide in the raw series suddenly stand out.

![Frequency Domain Dark Mode](../assets/img/graphics/post_11/dark/imgx_frequency_domain.webp){: .dark }
![Frequency Domain Light Mode](../assets/img/graphics/post_11/light/imgx_frequency_domain.webp){: .light }
_Figure 4.0: Time domain to frequency domain transformation via DFT, showing how sinusoidal components map to frequency magnitudes_

### 4.1 Series: what an infinite sum means

A series in the mathematical sense is a sum $$\sum_{n=0}^{\infty} u_n$$. It has no value by itself: we look at the partial sums $$S_N = \sum_{n=0}^{N} u_n$$ and ask whether they approach a limit. If they do, the series **converges** to it. The terms going to zero is necessary and not enough: $$\sum 1/n$$ grows without bound, $$\sum 1/n^2 = \pi^2/6$$.

The series to know first is the geometric one:

$$\sum_{n=0}^{\infty} \phi^n = \frac{1}{1 - \phi}, \qquad \lvert\phi\rvert < 1$$

It is already inside time series. Replace $$X_{t-1}$$ by its own definition again and again in $$X_t = \phi X_{t-1} + \varepsilon_t$$:

$$X_t = \sum_{j=0}^{\infty} \phi^j \varepsilon_{t-j}, \qquad \operatorname{Var}(X_t) = \sigma^2 \sum_{j=0}^{\infty} \phi^{2j} = \frac{\sigma^2}{1 - \phi^2}$$

For $$\lvert\phi\rvert < 1$$ old shocks fade and the sum converges. At $$\phi = 1$$ every shock stays at full weight, the sum diverges, and that is the random walk. **Wold's theorem** says this shape is general: a weakly stationary series with no perfectly predictable part can be written $$X_t = \sum_{j \ge 0} \psi_j \varepsilon_{t-j}$$ with $$\sum_j \psi_j^2 < \infty$$.

### 4.2 Fourier series

Now the terms are functions. Can a repeating shape be built from sines and cosines? For a function of period $$2\pi$$:

$$f(t) \sim \frac{a_0}{2} + \sum_{k=1}^{\infty} \big(a_k \cos kt + b_k \sin kt\big)$$

What makes this work is **orthogonality**: the product of two different waves averages to zero over a period.

$$\int_{-\pi}^{\pi} \sin kt \,\sin mt \, dt = \begin{cases} \pi & k = m \\ 0 & k \ne m \end{cases}$$

The same holds for cosines, and a sine against a cosine always gives zero. So multiply $$f$$ by one wave and integrate: every other term disappears, and one coefficient is left.

$$a_k = \frac{1}{\pi}\int_{-\pi}^{\pi} f(t)\cos kt \, dt, \qquad b_k = \frac{1}{\pi}\int_{-\pi}^{\pi} f(t)\sin kt \, dt$$

A coefficient is a projection: how much of this one wave is in $$f$$. With complex exponentials both fit in one line, $$f(t) \sim \sum_{k=-\infty}^{\infty} c_k e^{ikt}$$ with $$c_k = \frac{1}{2\pi}\int_{-\pi}^{\pi} f(t)\, e^{-ikt}\,dt$$.

![Partial Fourier sums of a square wave and their coefficients](../assets/img/graphics/post_11/dark/fourier-series.webp){: .dark }
![Partial Fourier sums of a square wave and their coefficients](../assets/img/graphics/post_11/light/fourier-series.webp){: .light }

For a square wave only the odd sines survive, with $$b_k = 4/(\pi k)$$. Each new term repairs part of the error left by the previous ones. Two things to read on the figure:

- **The energy converges.** $$\frac{1}{\pi}\int f^2 = \frac{a_0^2}{2} + \sum_{k \ge 1} (a_k^2 + b_k^2)$$ (Parseval). The first wave alone holds 81 % of it, the first two 90 %. The mean squared error of $$S_N$$ goes to zero, and no other sum of the same $$N$$ waves does better.
- **The jump does not.** Next to the discontinuity $$S_N$$ overshoots by about 9 % of the jump for every $$N$$. The bump gets thinner, not lower (Gibbs phenomenon). Convergence on average is weaker than convergence at every point.

How fast the coefficients fall tells how smooth the function is: a jump gives $$1/k$$, a corner gives $$1/k^2$$.

### 4.3 Fourier with frequency: the Discrete Fourier Transform

Data are not a periodic function, they are $$N$$ numbers. The **Discrete Fourier Transform (DFT)** breaks them into $$N$$ sinusoidal components, and the inverse puts them back exactly:

$$X(\omega_k) = \sum_{t=0}^{N-1} x_t e^{-i2\pi k t/N}, \qquad x_t = \frac{1}{N}\sum_{k=0}^{N-1} X(\omega_k)\, e^{i2\pi kt/N}, \quad k = 0, 1, \ldots, N-1$$

where $$\omega_k = 2\pi k/N$$ is the frequency and $$i = \sqrt{-1}$$. Each frequency $$\omega_k$$ tells you how much a particular cycle contributes to the overall signal: $$k$$ full turns in $$N$$ steps, so a period of $$N/k$$ steps. For a real series $$X(\omega_{N-k})$$ is the conjugate of $$X(\omega_k)$$, so only $$k \le N/2$$ carries information.

**Why sines and not other shapes.** Put a wave $$e^{i\omega t}$$ through any filter that is linear and the same at all times, $$y_t = \sum_j h_j x_{t-j}$$. Out comes the same wave, multiplied by one number:

$$y_t = H(\omega)\, e^{i\omega t}, \qquad H(\omega) = \sum_j h_j e^{-i\omega j}$$

Waves are never mixed with each other, so a filter is fully described by how much it keeps of each frequency. The operations of the earlier sections are such filters:

| Operation | $$\lvert H(\omega)\rvert^2$$ | Effect |
| --- | --- | --- |
| Differencing $$x_t - x_{t-1}$$ | $$4\sin^2(\omega/2)$$ | removes slow movement (trend), amplifies fast noise |
| Moving average of $$k$$ points | $$\dfrac{\sin^2(k\omega/2)}{k^2 \sin^2(\omega/2)}$$ | keeps slow movement, erases cycles of period $$k$$ |
| Seasonal difference $$x_t - x_{t-s}$$ | $$4\sin^2(s\omega/2)$$ | removes the cycle of period $$s$$ and its harmonics |

### 4.4 Energy: periodogram and spectral density

The **energy** of a series is $$\sum_t x_t^2$$. Parseval's identity says the transform keeps it, only spread differently:

$$\class{m-sig}{\sum_{t=0}^{N-1} x_t^2} = \class{m-wgt}{\frac{1}{N}\sum_{k=0}^{N-1} \lvert X(\omega_k)\rvert^2}$$

Each term on the right is the share of one frequency. That share is the **periodogram**, which estimates the power spectral density:

$$I(\omega_k) = \frac{1}{N}\left\lvert X(\omega_k)\right\rvert^2 = \frac{1}{N}\left\lvert\sum_{t=0}^{N-1} x_t e^{-i2\pi k t/N}\right\rvert^2$$

It shows how variance spreads across frequencies. A peak marks a dominant cycle — a spike at frequency $$\omega$$ means a cycle with period $$T = 2\pi/\omega$$.

![A noisy series, its periodogram and the conservation of energy](../assets/img/graphics/post_11/dark/fourier-spectrum.webp){: .dark }
![A noisy series, its periodogram and the conservation of energy](../assets/img/graphics/post_11/light/fourier-spectrum.webp){: .light }

In this simulated series two cycles are buried in noise. In time you can guess the slow one; in frequency both stand alone, and they hold 82 % of the energy. The amplitude of a cycle is read back as $$2\lvert X(\omega_k)\rvert/N$$.

For stationary processes, the **spectral density** $$S(\omega)$$ ties back to the autocovariance function $$\gamma(h)$$:

$$S(\omega) = \sum_{h=-\infty}^{\infty} \gamma(h) e^{-i\omega h}, \qquad \gamma(h) = \frac{1}{2\pi}\int_{-\pi}^{\pi} S(\omega)\, e^{i\omega h}\, d\omega$$

It's the Fourier transform of the autocovariance (the ACF before dividing by $$\gamma(0)$$) — which is another way of saying the time domain and the frequency domain are two views of the same object. At $$h = 0$$ the second formula reads: the variance is the area under the spectrum, divided by $$2\pi$$. For an AR(1) process,

$$S(\omega) = \frac{\sigma^2}{1 - 2\phi\cos\omega + \phi^2}$$

so a positive $$\phi$$ puts the energy at low frequencies (smooth series) and a negative one at high frequencies.

One warning: the raw periodogram of noise does not get smoother with more data, you only get more frequencies. Average over segments or neighbours (Welch's method) before reading small peaks.

{% include embed/youtube.html id='jnxqHcObNK4' %}

### 4.5 Fourier with time

The spectrum sums over the whole record: it says which frequencies exist, not when. (The timing is still in the phases of $$X(\omega_k)$$, which the squared size throws away.) Two tones played together and the same two tones played one after the other have almost the same spectrum. The fix is the **Short-Time Fourier Transform (STFT)**: slide a window $$w$$ along the series and transform what is inside.

$$\text{STFT}(\tau, \omega) = \sum_t x_t\, w(t - \tau)\, e^{-i\omega t}$$

The squared size of this is the **spectrogram**: energy at each time and frequency.

![Same spectrum, different spectrograms](../assets/img/graphics/post_11/dark/time-frequency.webp){: .dark }
![Same spectrum, different spectrograms](../assets/img/graphics/post_11/light/time-frequency.webp){: .light }

The price is the window length. A long window separates close frequencies but blurs the moment; a short one does the opposite. This is the **uncertainty principle:**

$$\Delta t \cdot \Delta f \geq \frac{1}{4\pi}$$

The STFT is stuck with one fixed resolution for all frequencies.

### 4.6 Wavelet Transforms

Fourier assumes the frequencies stay put. When they don't, **wavelet transforms** step in, swapping the fixed sines for localized basis functions. Take one short wave, the **mother wavelet** $$\psi$$, stretch it by a scale $$a$$, move it to position $$b$$:

$$\psi_{a,b}(t) = \frac{1}{\sqrt{a}}\, \psi\!\left(\frac{t-b}{a}\right), \qquad W(a,b) = \int_{-\infty}^{\infty} x(t)\, \psi_{a,b}^*(t)\, dt$$

$$a$$ is the scale (inversely related to frequency), $$b$$ is the position in time, and $$*$$ denotes complex conjugate. The factor $$1/\sqrt{a}$$ gives every stretched copy the same energy. $$W(a,b) = \langle x, \psi_{a,b}\rangle$$ measures how similar the signal is to the wavelet at that scale and place, the same projection idea as a Fourier coefficient.

![Wavelets at three scales, and the two ways to tile time and frequency](../assets/img/graphics/post_11/dark/wavelet-tiles.webp){: .dark }
![Wavelets at three scales, and the two ways to tile time and frequency](../assets/img/graphics/post_11/light/wavelet-tiles.webp){: .light }

The window now follows the scale: short at high frequencies to catch rapid changes, long at low frequencies to separate slow trends.

#### Mother wavelets

Common choices include:

- **Morlet wavelet:** $$\psi(t) = e^{i\omega_0 t}e^{-t^2/2}$$, which provides excellent time-frequency localization. Scale $$a$$ answers to the frequency $$\omega_0/(2\pi a)$$
- **Mexican Hat wavelet:** for edge detection
- **Haar wavelet:** for discrete decomposition

### 4.7 Wavelet energy and the scalogram

A wavelet must average to zero and satisfy the **admissibility condition** $$C_\psi = \int_0^\infty \lvert\hat{\psi}(\omega)\rvert^2 / \omega \; d\omega < \infty$$. Then, for a real wavelet, the energy is again conserved and the signal can be rebuilt:

$$
\begin{aligned}
E = \int \lvert x(t)\rvert^2 dt &= \frac{1}{C_\psi}\int_0^\infty\!\!\int_{-\infty}^{\infty} \lvert W(a,b)\rvert^2 \,\frac{db\,da}{a^2} \\
x(t) &= \frac{1}{C_\psi} \int_0^\infty\!\!\int_{-\infty}^{\infty} W(a,b)\, \psi_{a,b}(t) \, \frac{db \, da}{a^2}
\end{aligned}
$$

(With the complex Morlet wavelet and a real signal the constant in front is $$2/C_\psi$$, because the wavelet only looks at positive frequencies.) The **scalogram** draws this energy as a heatmap over time and scale. Summing it over time gives the energy of each scale; summing over scales gives the energy at each moment.

![Signal, scalogram, energy per scale and energy over time](../assets/img/graphics/post_11/dark/wavelet-scalogram.webp){: .dark }
![Signal, scalogram, energy per scale and energy over time](../assets/img/graphics/post_11/light/wavelet-scalogram.webp){: .light }

Three things are in the signal and each has its own shape: the slow tone is a horizontal band, the burst is a spot with a time and a frequency, the click is a thin vertical line that narrows toward high frequencies. A Fourier spectrum would show the click as a little of every frequency, with no date.

Divided by $$\sqrt{C_\psi}$$, the transform is therefore an isometry from $$L^2(\mathbb{R})$$ into $$L^2$$ of the time-scale plane, and if $$\psi$$ is smooth so are the coefficients, as functions of $$a$$ and $$b$$.

#### Wavelet Gradient

The **gradient of the wavelet transform** provides crucial information about how wavelet coefficients change across the time-frequency plane:

$$\nabla W(a,b) = \left(\frac{\partial W}{\partial a}, \frac{\partial W}{\partial b}\right)$$

This gradient captures two essential dynamics:

- $$\frac{\partial W}{\partial a}$$ reveals how energy concentration changes across scales (frequencies)
- $$\frac{\partial W}{\partial b}$$ shows temporal evolution of spectral content

The gradient magnitude $$\lvert\nabla W\rvert$$ identifies ridges in the scalogram—curves of maximum energy concentration that trace evolving frequency components over time.
These ridges are particularly valuable for extracting instantaneous frequency trajectories in non-stationary signals, enabling precise characterization of chirps, glissandos, and other time-varying phenomena.

It is also used for edge detection, gradient-guided denoising, and **synchrosqueezing**, which sharpens the picture by moving coefficients along the frequency axis using the time derivative of their phase.

### 4.8 When to Use Spectral Methods

**Spectral methods excel when your data has complex cyclical structures:**

- Think economic cycles, biological rhythms, or signal processing applications
- Use Fourier for stationary periodic patterns
- Use wavelets when frequency content varies over time, such as:
  - Seismic signals
  - Speech analysis
  - Financial time series with regime changes
  - Any signal with transient events and non-stationary characteristics

---

## 5. Multivariate Time Series and Causality

One series at a time only gets you so far. Once several move together, you want the relationships between them, not just each in isolation. 

### 5.1 Vector Autoregression

Stack the series in a vector $$X_t$$. A VAR(1) is the AR(1) with a matrix in place of the number:

$$X_t = c + A X_{t-1} + \varepsilon_t$$

Unrolling it gives the geometric series of section 4.1 again, now $$\sum_j A^j \varepsilon_{t-j}$$. It converges when every eigenvalue of $$A$$ has a size below 1: that is the stationarity condition. The entry $$A_{ij}$$ says how much yesterday's series $$j$$ moves today's series $$i$$.

### 5.2 Cointegration

The problem first. Regress one random walk on another, completely unrelated, and you will often get a large $$R^2$$ and a "significant" slope, because both merely drift. This is **spurious regression**. Differencing cures it, and also throws away any link between the levels.

Some pairs do have such a link: two prices of the same good in two cities, a short and a long interest rate. Each one wanders, the gap between them does not. Formally, $$x_t$$ and $$y_t$$ are both integrated of order one, and there is a $$\beta$$ for which

$$z_t = y_t - \beta x_t - c \quad \text{is stationary}$$

![A cointegrated pair and an unrelated pair with their spreads](../assets/img/graphics/post_11/dark/cointegration.webp){: .dark }
![A cointegrated pair and an unrelated pair with their spreads](../assets/img/graphics/post_11/light/cointegration.webp){: .light }

On the left both series follow one common random walk, so the spread returns to zero; its autoregressive weight is 0.60. On the right the two walks are independent: the best line still leaves a spread that wanders, with a weight of 0.96.

**Engle–Granger test.** Regress $$y$$ on $$x$$, then test the residual $$z_t$$ for a unit root. Because $$\beta$$ was chosen to make $$z$$ look as stable as possible, the usual ADF thresholds are too easy: for two series with a constant the 5 % value is about $$-3.34$$ instead of $$-2.86$$. `statsmodels.tsa.stattools.coint` uses the right ones. For more than two series, use the **Johansen** test, which counts the independent stationary combinations.

**Error correction.** Cointegrated series can be modelled in differences without losing the link:

$$\Delta y_t = \alpha\, \underbrace{(y_{t-1} - \beta x_{t-1} - c)}_{\text{how far from equilibrium}} + \gamma\, \Delta x_{t-1} + \varepsilon_t, \qquad \alpha < 0$$

Today's move pulls back part of yesterday's gap, and $$\lvert\alpha\rvert$$ is the speed of that return.

### 5.3 Granger causality

Fit two models for $$y$$, one blind to $$x$$ and one that sees it:

$$\class{m-src}{y_t = a_0 + \sum_{i=1}^{p} a_i y_{t-i} + u_t}, \qquad \class{m-flt}{y_t = a_0 + \sum_{i=1}^{p} a_i y_{t-i} + \sum_{i=1}^{p} b_i x_{t-i} + v_t}$$

The second can only fit better. The question is whether it fits better than chance would. With $$\text{RSS}$$ the sum of squared errors and $$n$$ usable observations,

$$F = \frac{(\text{RSS}_u - \text{RSS}_v)/p}{\text{RSS}_v/(n - 2p - 1)}$$

Under $$H_0: b_1 = \cdots = b_p = 0$$ this follows an $$F(p,\, n-2p-1)$$ distribution.

![Prediction errors without and with the past of the other series, and the F statistic in both directions](../assets/img/graphics/post_11/dark/granger.webp){: .dark }
![Prediction errors without and with the past of the other series, and the F statistic in both directions](../assets/img/graphics/post_11/light/granger.webp){: .light }

Here $$y$$ was built from yesterday's $$x$$. Adding it drops the error variance from 1.20 to 0.36 and $$F$$ is 905. In the other direction nothing is gained. `statsmodels.tsa.stattools.grangercausalitytests` runs this for several lags.

What can fool it:

- **Non-stationary data.** The distribution of $$F$$ no longer holds. Difference first, or use the Toda–Yamamoto procedure.
- **A common driver.** If $$z$$ moves $$x$$ first and $$y$$ later, $$x$$ "causes" $$y$$ without touching it.
- **Speed.** An effect faster than your sampling step appears as simultaneous and is not seen.

---

## 6. Ergodicity, Ensemble vs Time Averages, and Non-Ergodic Processes

**Ergodicity** is the quiet assumption that a time average equals an ensemble average — that watching one path over a long stretch tells you the same thing as watching many paths at a single moment. Most statistics takes it for granted. Plenty of real processes don't oblige.

### 6.1 Two averages

$$\underbrace{\frac{1}{T}\sum_{t=1}^{T} X_t}_{\text{one path, many times}} \qquad \text{against} \qquad \underbrace{E[X_t]}_{\text{many paths, one time}}$$

For a stationary series the variance of the time average is

$$\operatorname{Var}\Big(\frac{1}{T}\sum_{t=1}^{T} X_t\Big) = \frac{1}{T}\sum_{\lvert h\rvert < T}\Big(1 - \frac{\lvert h\rvert}{T}\Big)\gamma(h)$$

It goes to zero, so the time average reaches the mean, as soon as $$\gamma(h) \to 0$$. Stationary is not enough. Let $$X_t = \mu + \varepsilon_t$$ where $$\mu$$ is drawn once for each path: it is stationary, $$\gamma(h)$$ never drops below $$\operatorname{Var}(\mu)$$, and each path averages to its own $$\mu$$ for ever.

![Running time averages of an ergodic and a non-ergodic process](../assets/img/graphics/post_11/dark/ergodic-average.webp){: .dark }
![Running time averages of an ergodic and a non-ergodic process](../assets/img/graphics/post_11/light/ergodic-average.webp){: .light }

In **non-ergodic systems** (financial markets, evolutionary processes, path-dependent phenomena), the past isn't a fair sample of the future. Individual trajectories peel apart, and the idea of one stable "true" parameter starts to look shaky.

### 6.2 When the average is not what happens to you

Each round your wealth is multiplied by 1.5 on heads and by 0.6 on tails. Across many players the mean wealth grows by 5 % per round. One player who keeps playing multiplies the factors, so what counts is the average of their logarithms:

$$E[W_T] = 1.05^T, \qquad \frac{1}{T}\ln W_T \to \frac{1}{2}\ln 1.5 + \frac{1}{2}\ln 0.6 = \frac{1}{2}\ln 0.9 < 0$$

![Wealth of forty players, the average over players and the typical player](../assets/img/graphics/post_11/dark/multiplicative-bet.webp){: .dark }
![Wealth of forty players, the average over players and the typical player](../assets/img/graphics/post_11/light/multiplicative-bet.webp){: .light }

After 100 rounds the average over all players is 132 times the stake, and the typical player keeps 0.005 of it. The mean is carried by a few very lucky paths that you will almost surely not be.

### 6.3 Deciding under it

That changes the job entirely. Standard forecasting assumes the future resembles the past in a statistical sense; here it doesn't, and a single point forecast is the wrong output. What you want instead is a decision framework that survives being wrong.

In the game above, stake only a fraction $$f$$ of your wealth. The growth rate along one life is

$$g(f) = \tfrac{1}{2}\ln(1 + 0.5f) + \tfrac{1}{2}\ln(1 - 0.4f), \qquad g'(f) = 0 \;\Longrightarrow\; f^* = 0.25$$

![Growth rate against the fraction staked, across players and along one life](../assets/img/graphics/post_11/dark/bet-size.webp){: .dark }
![Growth rate against the fraction staked, across players and along one life](../assets/img/graphics/post_11/light/bet-size.webp){: .light }

Same coin, same odds: at 25 % you grow, at 50 % you stand still, at 100 % you are ruined, while the average across players says more is always better. This is the **Kelly criterion**: maximize the expected logarithm, the quantity that a single long path actually follows.
