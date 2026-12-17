---
title: "Encoding in Machine Learning: Designing Categorical Geometry"
description: A geometric and statistical exploration of encoder families — from categorical mappings to latent spaces, positional signals, and semantic retrieval encoders
date: 2026-02-26
categories:
  - Machine Learning
  - Feature Engineering
tags:
  - encoding
  - ml-engineering
  - feature-design
  - modeling
  - transformers
  - representation-learning
pin: true
math: true
image:
  path: /assets/img/panels/panel15@4x.webp
---

## Introduction

Before a model learns, before a loss is minimized, before a gradient flows, a quieter decision is made.

How do we represent the world?

A categorical variable looks innocent. A column of regions. Product IDs. User segments. Device types. We call them "features" as if they were naturally numeric, as if the model were merely waiting for them to be formatted correctly.

But a category is not a number — it is a partition, a declaration that some observations are equivalent under a certain abstraction.

The moment we transform it, we decide something far more consequential than formatting. We decide whether two categories are neighbors or strangers, whether they lie on a line or float in orthogonal isolation, whether similarity is imposed or allowed to emerge. And once we decide, the model never questions that choice.

What is distance between "France" and "Germany"? Should "Premium" be twice "Standard"? When we collapse identity into expectation, are we modeling behavior — or leaking it?

To **encode** — from Latin _in-_ ("into") and _codex_ ("a book of rules") — is to inscribe something into a system. In machine learning, it is the transformation of information into numerical form so a model can process it. Encoding is the first act of modeling — where epistemology becomes geometry.

---

## 1. A Taxonomy of Encoder Families

Encoding is not one technique. It is a family of techniques, each answering a different question about what structure to impose and from where.

| Family           | What it encodes             | Geometry imposed                   | Typical domain     |
| ---------------- | --------------------------- | ---------------------------------- | ------------------ |
| **Categorical**  | discrete identity           | scalar or orthogonal basis         | tabular ML         |
| **Latent Space** | compressed structure        | learned manifold                   | generative models  |
| **Positional**   | sequence order              | frequency-based or learned offsets | Transformers, LLMs |
| **Semantic**     | meaning of objects or pairs | dense vector or scalar score       | NLP, retrieval     |

The choice of encoder family is not a preprocessing detail — it defines what the model is allowed to know about the world.

---

## 2. Categorical Encoders

Categorical encoding transforms discrete labels into numerical representations that machine learning models can process. The choice of encoding matters because it determines how categories are represented and whether any relationships between them are introduced.

| Encoder   | Geometric form   | Key assumption                    |
| --------- | ---------------- | --------------------------------- |
| Label     | 1D ordered axis  | Total ordering exists             |
| One-Hot   | Orthogonal basis | Categories fully independent      |
| Ordinal   | Ordered scalar   | Uniform rank spacing              |
| Target    | Conditional mean | Outcome tendency defines identity |
| Frequency | Density scalar   | Prevalence is predictive          |

### 2.1 Label Encoding

A straightforward way to represent categorical variables is to assign each category a unique integer. For example, the five regions can be encoded as North → 0, South → 1, East → 2, West → 3, and Central → 4. This creates a simple mapping between categories and integers, without requiring any parameters to be estimated.

However, this representation introduces an ordering that may not exist in the original data. It also makes the numerical distance between categories depend entirely on their assigned values. For example, North (0) and South (1) are numerically closer than North (0) and West (3), despite there being no inherent reason for this distinction.

The consequences become particularly clear when considering how a decision tree uses these values to construct splits:

| Region  | Encoding A | Encoding B |
| ------- | ---------- | ---------- |
| North   | 0          | 3          |
| South   | 1          | 0          |
| East    | 2          | 1          |
| West    | 3          | 4          |
| Central | 4          | 2          |

- **Split A** (`f(c) ≤ 1`): {North, South} vs {East, West, Central}
- **Split B** (`f(c) ≤ 1`): {South, East} vs {North, West, Central}

The model and the threshold are the same, yet the partitions differ because of a choice made before training.

A note on terminology: **label encoding** assigns an integer identifier to each category, while **ordinal encoding** assigns integers that reflect a real order among categories.

### 2.2 One-Hot Encoding

One-hot encoding represents each category using a separate binary feature. A category receives a value of 1 in its corresponding column and 0 in all other columns. For example, encoding three countries produces the following representation:

|Observation|is_France|is_Germany|is_UK|
|---|---|---|---|
|obs_1|1|0|0|
|obs_2|0|1|0|
|obs_3|0|0|1|

Unlike integer encoding, this representation does not assign an order to categories. Each category occupies its own dimension, and the distance between any two distinct categories is identical. France is therefore no closer to Germany than it is to the UK. This prevents the model from interpreting arbitrary numerical relationships that do not exist in the original data.

However, this approach becomes increasingly expensive as the number of categories grows. Consider a feature containing 500 product IDs: one-hot encoding creates 500 binary columns, with each observation containing only a single 1 and 499 zeros. This produces a high-dimensional, sparse representation.

The problem is not only computational. Each category effectively receives its own coefficient, which must be estimated from the observations belonging to that category. If a product appears only three times in the training data, its corresponding coefficient is informed by just those three observations, making the estimate potentially unstable. Memory requirements also grow with the number of categories, although sparse storage can substantially reduce this cost.

When a linear model includes an intercept, one dummy column is typically dropped to avoid perfect multicollinearity (the dummy variable trap).

The central trade-off is therefore between representation and estimation: one-hot encoding avoids imposing an artificial ordering or distance between categories, but can produce high-dimensional representations with poorly estimated coefficients when many categories are rare.

### 2.3 Target Encoding

Target encoding takes a different approach from the previous methods. Rather than assigning an arbitrary number to each category or creating a separate binary feature, it uses the target variable to determine the numerical representation. Each category is replaced by the average target value observed for that category:

$$ c \mapsto \mathbb{E}[Y \mid C = c] $$

For example, if the target represents whether a customer makes a purchase, the category "Electronics" might receive an encoding of 0.73, indicating an average purchase rate of 73% among observations belonging to that category. Categories with similar target averages receive similar numerical representations, regardless of their original labels.

However, this estimate becomes unreliable when a category appears only a few times. A small number of observations may produce an average that does not accurately reflect the category's underlying behaviour. To address this, smoothing combines the category average with the global target average:

$$ \hat{\mu}_c = \frac{n_c \mu_c + \alpha \mu}{n_c + \alpha} $$

Here, $n_c$ is the number of observations in category $c$, $\mu_c$ is its observed target mean, $\mu$ is the global target mean, and $\alpha$ controls the strength of smoothing.

When a category has few observations, its encoding is pulled closer to the global mean. As more observations become available, its own target average receives greater weight. This reduces the influence of unreliable estimates, trading some bias for lower variance.

> **Target leakage** — if an observation contributes to its own encoding, its target value becomes indirectly available to the model through the encoded feature. This can make training performance appear better than it actually is.
{: .prompt-warning }

To prevent this, target encodings should be computed using out-of-fold statistics: each observation is encoded using target information from other folds, excluding the fold to which it belongs. The example below uses leave-one-out (one observation per fold) and no smoothing.

**Naïve encoding (leaky):** each observation contributes to its category average, including its own target.

| Obs | Category | $y$  | Encoded value | Self-contribution |
| --- | -------- | ---- | ------------- | ----------------- |
| 1   | A        | 1.00 | 0.75          | Yes               |
| 2   | A        | 0.50 | 0.75          | Yes               |
| 3   | B        | 0.20 | 0.20          | Yes               |

**Out-of-fold encoding:** each observation is encoded without its own target. Observation 3 is the only member of B, so it falls back to the global mean of the other observations.

| Obs | Category | $y$  | Encoded value | Self-contribution |
| --- | -------- | ---- | ------------- | ----------------- |
| 1   | A        | 1.00 | 0.50          | No                |
| 2   | A        | 0.50 | 1.00          | No                |
| 3   | B        | 0.20 | 0.75          | No                |

The difference is important: the first approach allows observations to influence their own features, while the second ensures that each training observation is encoded using information from other observations.

### 2.4 Frequency Encoding

Frequency encoding represents each category by how frequently it occurs in the dataset. Instead of assigning an arbitrary integer or using the target variable, each category is replaced by its proportion of observations:

$$
c \mapsto \frac{n_c}{N}
$$

For example, if a category appears in 40% of the observations, it receives an encoding of 0.40. Categories that occur equally often receive the same numerical representation, regardless of their identity or relationship with the target.

This method is simple, computationally inexpensive, and does not use target information, making it less susceptible to target leakage. However, it assumes that category frequency provides useful information to the model. Two categories may occur equally often but have very different relationships with the outcome. Frequency encoding cannot distinguish between them because their identities are lost in the transformation.

Its main limitation is therefore information loss: it preserves how common a category is, but not what makes it different from other categories.

---

## 3. Latent Space Encoders

Categorical encoders map a predefined set to a predefined space. Latent space encoders do something fundamentally different: they learn the encoding itself from data.

The idea is compression. Take a high-dimensional input — an image, a user session, a molecular graph — and squeeze it through a bottleneck into a low-dimensional code $z$. Whatever survives the bottleneck is, by construction, the information the model found most useful. The resulting [**latent space**](https://en.wikipedia.org/wiki/Latent_space) is a coordinate system the model invented: items that resemble each other land close together, items that differ land far apart, and the axes of variation are discovered rather than prescribed.

All autoencoder variants share the encoder–decoder skeleton but differ in what they regularize, what they corrupt, or what architecture they impose — the objective function is where the design choices live.

### 3.1 Autoencoders

The simplest latent encoder is the autoencoder: force a neural network to reproduce its own input, but make it pass through a narrow bottleneck first. Whatever the network keeps is what matters; whatever it drops is redundant.

- **Encoder** $f_\theta$ — compresses the input down to a small code $z$.
- **Decoder** $g_\phi$ — reconstructs the original input from $z$ alone.

$$
z = f_\theta(x), \qquad \hat{x} = g_\phi(z), \qquad \mathcal{L} = \|x - g_\phi(f_\theta(x))\|^2
$$

The information bottleneck — $\dim(z) \ll \dim(x)$ — forces the encoder to retain the most informative structure and discard redundancy. Unlike truncated PCA, the encoder is nonlinear and can exploit higher-order structure.

**Simple example — tabular data.** A user profile has 8 features: age, tenure, monthly spend, login frequency, number of products, support tickets, days since last purchase, account tier.


![Autoencoder simple example](../assets/img/graphics/post_15/dark/vanilla-ae.webp){: .dark }

![Autoencoder simple example](../assets/img/graphics/post_15/light/vanilla-ae.webp){: .light }
_Figure 1.0: illustration of a classic Autoencoder neural network architecture._


After training, $z_1$ might separate high-value from low-value users and $z_2$ might separate active from churned — but those labels are never given. The geometry emerges from what the decoder needs to reconstruct.


No prior is placed on $z$. The latent space is organized however minimizes the loss — which makes autoencoders effective for anomaly detection (out-of-distribution inputs reconstruct poorly) but unreliable for generation (arbitrary points in $\mathcal{Z}$ decode to noise).

> **Reconstruction ≠ prediction** — the encoder may retain high-variance but low-signal dimensions because they help reconstruction, while discarding low-variance but high-signal dimensions. A good reconstruction embedding is not necessarily a good predictive one.
{: .prompt-tip }

### 3.2 Variational Autoencoders

A standard autoencoder learns to compress an input into a lower-dimensional latent representation and reconstruct it. However, its training objective focuses primarily on reconstruction quality; it does not explicitly constrain the distribution of latent representations. Consequently, the latent space may contain irregularly distributed clusters and regions that the decoder has never encountered during training.

A **Variational Autoencoder (VAE)** addresses this limitation by representing each input not as a single point, but as a probability distribution in the latent space. Its architecture still consists of an encoder and a decoder, but the encoder outputs two vectors instead of one:

- **Mean ($\mu$):** determines the central position of the latent distribution.
- **Standard deviation ($\sigma$):** determines its spread along each latent dimension.

For example, an encoder might produce $\mu = [0.70, -1.20]$ and $\sigma = [0.15, 0.30]$. Rather than assigning the input a fixed latent position, the model defines a Gaussian distribution from which a latent vector can be sampled:

$$
z \sim \mathcal{N}\left(\mu, \operatorname{diag}(\sigma^2)\right)
$$

The decoder then reconstructs the input from the sampled latent vector $z$.

**Intuition:** Instead of assigning each input a fixed position, the encoder learns a distribution over possible latent representations. Sampling introduces variability, while regularization encourages these distributions to remain close to a shared prior. Together, these mechanisms encourage a smoother and more structured latent space, making it possible to sample new latent points and decode them into new observations.

**The reparameterization trick** makes this sampling operation compatible with gradient-based optimization. Direct sampling is not differentiable with respect to the distribution parameters. Instead, the model samples independent noise $\varepsilon \sim \mathcal{N}(0,I)$ and transforms it:

$$
z = \mu_\theta(x) + \sigma_\theta(x) \odot \varepsilon
$$

Here, $\odot$ denotes element-wise multiplication. For example, given $\mu = [0.70, -1.20]$, $\sigma = [0.15, 0.30]$, and $\varepsilon = [0.50, -0.80]$, the resulting latent vector is:

$$
z = [0.70 + 0.15(0.50), -1.20 + 0.30(-0.80)]
$$

$$
z = [0.775, -1.44]
$$

On each forward pass, a different noise vector may be sampled. Since the noise is independent of the encoder parameters, gradients can propagate through the deterministic transformation and update $\mu_\theta(x)$ and $\sigma_\theta(x)$ during backpropagation.

**Visual example:** In an MNIST VAE, latent points associated with different digits can occupy distinguishable regions of the latent space. Interpolating between two latent points may produce a gradual transition between their decoded images. This illustrates how a regularized latent space can support meaningful interpolation, although the quality of the transition depends on how well the model has learned the underlying data distribution.

**Why reconstruction loss alone is not enough.** Minimizing a reconstruction objective such as $\|x-\hat{x}\|^2$ gives the encoder no explicit incentive to organize the regions between training points. It may therefore produce a latent space with irregularly distributed clusters and poorly represented regions. For generative modeling, two desirable properties are:

- **Continuity:** nearby latent points should ideally decode into similar outputs.
- **Completeness:** points sampled from the assumed latent distribution should ideally correspond to meaningful outputs.

Without regularization, the encoder can distribute latent representations arbitrarily, leaving regions that are poorly represented by the training data. This motivates the use of the **Kullback–Leibler divergence**.

#### KL Divergence as a Regularizer

To understand how a VAE regularizes its latent space, we first need a measure of how different two probability distributions are. The **Kullback–Leibler (KL) divergence** measures the discrepancy between a probability distribution $P$ and a reference distribution $Q$.

For continuous distributions, it is defined as:

$$
D_{\mathrm{KL}}(P \| Q) = \int P(z)\log\left(\frac{P(z)}{Q(z)}\right)\,dz
$$

For discrete distributions, the corresponding expression is:

$$
D_{\mathrm{KL}}(P \| Q) = \sum_i P(i)\log\left(\frac{P(i)}{Q(i)}\right)
$$

KL divergence is non-negative, but it is not a true distance because it is asymmetric:

$$
D_{\mathrm{KL}}(P \| Q) \neq D_{\mathrm{KL}}(Q \| P)
$$

It can be interpreted as the additional information cost associated with using $Q$ to approximate $P$. When the two distributions are identical, the divergence is zero; differences between them produce a positive divergence.

![KL divergence — forward vs reverse](/assets/img/graphics/post_15/kl-divergence.webp){: width="650" .center}
_Figure 3.0: KL divergence fitting a simple distribution (red) to a complex one (blue). Left: identical distributions, $D_{\mathrm{KL}} = 0$. Centre and right: as the approximation concentrates on different modes, divergence increases. [source](https://www.amazon.com/Pattern-Recognition-Learning-Information-Statistics/dp/0387310738)_

In a VAE, the two distributions being compared are the encoder's approximate posterior $q_\theta(z \mid x)$ and a prior distribution, typically the standard normal distribution $\mathcal{N}(0,I)$. The regularization term is therefore:

$$
D_{\mathrm{KL}}\left(q_\theta(z \mid x) \| \mathcal{N}(0,I)\right)
$$

Minimizing this divergence encourages each approximate posterior to remain close to the prior. This discourages the encoder from placing latent distributions arbitrarily throughout the latent space and promotes a more regular overall organization. As a result, regions between encoded observations are more likely to be represented by meaningful latent points.

Importantly, KL regularization does not guarantee continuity or completeness. Rather, it encourages a latent organization that makes sampling and interpolation more effective.

#### The ELBO Objective

The VAE balances two objectives: reconstructing the input accurately and keeping its approximate posterior close to the prior. This trade-off is expressed through the **Evidence Lower Bound (ELBO)**. The negative ELBO is commonly minimized during training:

$$
\mathcal{L}_{\mathrm{VAE}} =
-\mathbb{E}_{q_\theta(z \mid x)}
\left[\log p_\phi(x \mid z)\right]
+
D_{\mathrm{KL}}\left(q_\theta(z \mid x) \| \mathcal{N}(0,I)\right)
$$

The first term is the reconstruction loss, expressed through the negative log-likelihood of the observation under the decoder. The second term is the KL regularization term, which encourages the approximate posterior to remain close to the prior.

For a Gaussian observation model with fixed variance, the reconstruction term is proportional to the squared reconstruction error. Under this assumption, the objective can be written in a simplified form:

$$
\mathcal{L} =
\|x-\hat{x}\|^2
+
D_{\mathrm{KL}}\left(q_\theta(z \mid x) \| \mathcal{N}(0,I)\right)
$$

The two terms play complementary roles. Reconstruction alone can produce scattered latent clusters with poorly represented regions. KL regularization alone can make the approximate posterior independent of the input, preventing the latent representation from retaining useful information. Combining both encourages a latent space that retains information about the input while remaining regularized.

![Latent space: reconstruction only vs KL only vs both](/assets/img/graphics/post_15/kl-latent-space.webp){: width="700" .center}
_Figure 3.1: MNIST latent spaces trained with reconstruction loss only, KL divergence only, and both combined (ELBO). Only the combination produces a space that is both structured and complete. [source](https://www.ibm.com/think/topics/latent-space)_

A further extension is the **$\beta$-VAE**, which introduces a scalar coefficient to control the strength of KL regularization:

$$
\mathcal{L}_{\beta\text{-VAE}} =
-\mathbb{E}_{q_\theta(z \mid x)}
\left[\log p_\phi(x \mid z)\right]
+
\beta D_{\mathrm{KL}}\left(q_\theta(z \mid x) \| \mathcal{N}(0,I)\right)
$$

When $\beta > 1$, the model places greater emphasis on regularization, potentially encouraging more disentangled latent representations at the expense of reconstruction fidelity. When $\beta < 1$, the regularization is weaker, allowing the latent distributions to deviate further from the prior.

| Property | Autoencoder | VAE |
|---|---|---|
| Latent representation | Deterministic point | Probability distribution |
| Latent structure | Not explicitly regularized | Regularized toward $\mathcal{N}(0,I)$ |
| Gradient through latent representation | Direct | Via reparameterization |
| Sampling new points | No explicit sampling prior | Sampling guided by the prior |
| Training objective | Reconstruction loss | Reconstruction + KL divergence |

### 3.3 A Note on Latent Space Geometry

The latent-space formulation discussed above generally assumes $\mathcal{Z} = \mathbb{R}^d$, a flat Euclidean space. However, this is a modeling choice rather than a universal requirement. Different geometric structures can provide more suitable representations depending on the relationships present in the data.

![Euclidean vs Non-Euclidean geometries](/assets/img/graphics/post_15/geometries.webp){: width="500" .center}
_Figure 3.2: Euclidean, spherical, and hyperbolic geometries — each defines different geodesics and distance growth rates. [source](https://manifoldsunfolded.com/2025/06/13/spherical-geometry-another-kind-of-non-euclidean-geometry/)_

In **Euclidean geometry**, geodesics are straight lines and distances follow the familiar flat-space metric. In **spherical geometry**, the space has positive curvature, and geodesics follow great circles. In **hyperbolic geometry**, the space has constant negative curvature and expands exponentially with distance from a reference point.

This distinction becomes particularly important when representing hierarchical data. A tree with branching factor $b$ contains approximately $b^k$ nodes at depth $k$. Its number of nodes therefore grows exponentially with depth. Representing such structures in low-dimensional Euclidean space can require substantial distortion, whereas hyperbolic geometry naturally accommodates exponential volume growth.

**The Lorentz and Poincaré models** provide two common representations of hyperbolic space. They describe the same underlying geometry but use different mathematical constructions.

![Lorentz model and Poincaré disk](/assets/img/graphics/post_15/lorentz-poincare.jpg){: width="600" .center}
_Figure 3.3: The Lorentz hyperboloid (left) projects onto the Poincaré disk (right) — boundary points are exponentially far from the center. [source](https://www.linkedin.com/posts/kavishka-abeywardhana-01b891214_machine-learning-in-hyperbolic-space-activity-7400212028520587264-_Iu8/)_

The **Lorentz model** represents hyperbolic space as a hyperboloid embedded in a higher-dimensional Minkowski space. In two dimensions, it can be defined as:

$$
\mathbb{H}^2 =
\left\{
x \in \mathbb{R}^3
\mid
-x_0^2+x_1^2+x_2^2=-1,\; x_0>0
\right\}
$$

The associated Lorentzian inner product is:

$$
\langle x,y\rangle_L =
-x_0y_0+x_1y_1+x_2y_2
$$

The **Poincaré disk model**, on the other hand, represents the same hyperbolic geometry within the unit disk:

$$
\mathbb{D} =
\left\{
(u,v)\in\mathbb{R}^2
\mid
u^2+v^2<1
\right\}
$$

Although the disk is bounded in its Euclidean coordinates, its hyperbolic geometry is not. Points approaching the boundary become increasingly distant in hyperbolic distance. This property allows hierarchical structures to be represented with the root near the center and increasingly distant descendants toward the boundary.

The hyperbolic distance between two points $u$ and $v$ in the Poincaré disk is given by:

$$
d_{\mathbb{B}}(u,v) =
\operatorname{arcosh}\left(
1+
\frac{2\|u-v\|^2}
{(1-\|u\|^2)(1-\|v\|^2)}
\right)
$$

As either point approaches the boundary, its Euclidean norm approaches one and the denominator decreases. Consequently, the hyperbolic distance can become large even when the corresponding Euclidean coordinates remain close. This makes the Poincaré disk particularly useful for representing hierarchical relationships in a compact, low-dimensional space.

---

## 4. Positional Encoders

A Transformer has no built-in notion of order. Feed it "the cat sat on the mat" or "mat the on sat cat the" — it sees the same bag of tokens. Without help, every permutation is identical.

Positional encoders fix this by adding a position-dependent signal to each token before attention sees it. The token embedding carries *what* the word is; the positional encoding carries *where* it sits:

$$
x'_t = x_t + PE(t)
$$

| Variant                   | How position enters                  | Learnable | Extrapolates to longer sequences |
| ------------------------- | ------------------------------------ | --------- | -------------------------------- |
| Sinusoidal (Vaswani 2017) | additive, fixed                      | no        | yes (by design)                  |
| Learned absolute          | additive lookup table                | yes       | no                               |
| RoPE                      | multiplicative rotation in attention | partially | yes                              |
| ALiBi                     | additive bias on attention scores    | no        | yes                              |

### 4.1 Sinusoidal Positional Encoding

The original Transformer uses a clever trick: encode each position $t$ as a $d$-dimensional vector built from sine and cosine waves at different frequencies — fast-changing waves for fine position, slow-changing waves for coarse position:

$$
PE_{(t,\, 2i)} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad
PE_{(t,\, 2i+1)} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)
$$

The table below makes this concrete. Dimensions 0–1 (high frequency) change dramatically between adjacent positions — they tell the model whether two tokens are one step apart. Dimensions 2–3 (low frequency) barely move at short range and only differentiate tokens across long spans.

Using both sine and cosine at each frequency is deliberate: it means any shift $PE(t + \Delta)$ can be written as a linear transformation of $PE(t)$, so the model can learn to compute "how far apart?" as a simple operation.

| Position | dim 0 ($\sin$, high freq) | dim 1 ($\cos$, high freq) | dim 2 ($\sin$, low freq) | dim 3 ($\cos$, low freq) |
| :------: | :-----------------------: | :-----------------------: | :----------------------: | :----------------------: |
|    0     |           0.000           |           1.000           |          0.000           |          1.000           |
|    1     |           0.841           |           0.540           |          0.010           |          1.000           |
|    2     |           0.909           |          −0.416           |          0.020           |          1.000           |
|    3     |           0.141           |          −0.990           |          0.030           |          1.000           |
|    4     |          −0.757           |          −0.654           |          0.040           |          0.999           |

The inner product $PE(t)^\top PE(t')$ depends only on the offset $t - t'$, giving the model a built-in bias toward relative position. Since sinusoidal PE has no trainable components, it introduces zero estimation variance — its only bias comes from the design choice itself: the assumption that a fixed multi-frequency basis captures all the positional structure the model needs.

### 4.2 Relative and Rotary Variants

Modern large language models move position into attention rather than into token representations.

**RoPE** (Rotary Position Embedding) encodes position as a rotation applied to query and key vectors before computing attention. The rotation angle depends on the position difference, making attention scores inherently position-relative.

**ALiBi** (Attention with Linear Biases) adds a fixed negative slope to attention scores as a function of key-query distance — no vector modification required.

Both variants improve length generalization: a model trained on sequences of length 512 can be applied to sequences of length 2048 without degradation. This is where learned absolute PE fails — it introduces a trainable vector per position, so it has no representation for positions it never saw during training. RoPE and ALiBi sidestep this by encoding position as a relative offset rather than an absolute lookup, removing both the assumption bias of fixed sinusoids and the length generalisation variance of learned tables.

Positional encodings are not learned from labels — they are geometric injections. The model learns to use them; it does not learn what they are.

---

## 5. Semantic Encoders

Everything above encodes structure — categories, compressed data, position. Semantic encoders tackle a harder target: **meaning**. Given a sentence, a paragraph, or a document, they produce a representation that captures what the text is *about*, not just what symbols it contains.

The central question: how similar is A to B?

| Encoder type  | Input                       | Output       | Similarity computation         |
| ------------- | --------------------------- | ------------ | ------------------------------ |
| Bi-encoder    | single text                 | dense vector | $f(q)^\top f(d)$ (dot product) |
| Cross-encoder | text pair $(q, d)$          | scalar score | full attention over the pair   |
| Poly-encoder  | query + multiple candidates | weighted sum | intermediate between the two   |

### 5.1 Bi-Encoders

The simplest approach: encode the query and the document separately, then compare their vectors.

$$
s(q, d) = f_\theta(q)^\top f_\theta(d)
$$

Because $f_\theta(d)$ can be precomputed for all documents, retrieval scales to billions of candidates via approximate nearest neighbor search.

**Example**: query _"early symptoms of diabetes"_ → 768-dim vector $q$. Document _"Fatigue and frequent urination are early signs of high blood sugar"_ → 768-dim vector $d$, computed once and stored. Similarity = $q^\top d = 0.87$. Nothing in this score knows that "early" in the query aligns with "early signs" in the document — the match is purely geometric, between two independently computed vectors.

The constraint is strong: each representation must be independently sufficient. The model cannot attend to tokens in $d$ while encoding $q$, so relationships that only emerge when query and document are read together are invisible to it — a structural bias built into the architecture. In exchange, document representations are computed once and reused for every query, eliminating the inference variance that comes from per-pair computation.

### 5.2 Cross-Encoders

What if the model could examine the query and document together rather than encoding them independently?

This is the principle behind a **cross-encoder**. It concatenates both sequences into a single input and processes them jointly:

$$  
s(q,d)=f_\theta\bigl([\text{CLS}]\; q\; [\text{SEP}]\; d\; [\text{SEP}]\bigr)  
$$

Unlike a bi-encoder, a cross-encoder allows query and document tokens to interact through **joint self-attention** across the transformer layers.

For example, the model can directly relate _"symptoms"_ to _"signs"_ or _"diabetes"_ to _"blood sugar"_. Rather than comparing two independently generated vectors, it builds contextual representations in which each sequence can influence the interpretation of the other.

The final representation is passed through a scoring head to produce a single relevance score.

|**Property**|**Bi-Encoder**|**Cross-Encoder**|
|---|---|---|
|Processing|Query and document encoded independently|Query and document processed jointly|
|Document precomputation|Yes|No|
|Query-time computation|Efficient ANN search|Forward pass per candidate pair|
|Token interaction|No direct interaction|Joint self-attention|
|Typical role|First-stage retrieval|Second-stage reranking|

The advantage comes at a computational cost: every query-document pair requires a separate forward pass. Document representations therefore cannot be precomputed and reused for arbitrary queries.


> In practice, the two architectures complement each other: a bi-encoder retrieves a manageable candidate set at scale, then a cross-encoder reranks those candidates to improve precision.
{: .prompt-tip }

**An important distinction:** A cross-encoder generates internal vector representations (hidden states), but it does not produce independently reusable query or document embeddings. Its output is a relevance score conditioned on the entire pair.

---

## Conclusion

Most engineers think the model is where intelligence lives. It isn't — it lives in the representation.

Once a categorical variable has been embedded into $\mathbb{R}^k$, the model can only reason within that geometry. It cannot undo an imposed order, rediscover collapsed identity, or remove leakage baked into expectation. The hypothesis space is shaped long before training begins.

If you cannot articulate the geometry your encoding imposes — the metric it defines, the assumptions it encodes — then you are not controlling your model. You are guessing at its world.

The model is not misunderstanding the data. It is faithfully executing the geometry you gave it.
