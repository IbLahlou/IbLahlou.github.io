---
title: Acoustic Operations and Foundations of Speech Processing
description: Core signal processing operations that underpin all speech recognition and synthesis systems.
date: 2025-11-18
categories:
  - Machine Learning
  - Data Science
  - Signal Processing
  - Speech Processing
tags:
  - DSP
  - Acoustics
  - Fourier Transform
  - Filtering
  - Convolution
math: true
mermaid: true
image:
  path: /assets/img/panels/panel12@4x.webp
audio: /assets/audio/acoustic-models.mp3
listen_summary: "An 8-minute talk, not the article itself"
---

## Introduction

**ASR (Automatic Speech Recognition)** systems turn an audio waveform into text. At the heart of this process lies the **acoustic model**: a statistical mapping from audio features to sound units called **phones**.

A waveform is only a long list of numbers, thousands per second. The model cannot use it directly, so we transform it step by step, and each section below is one step:

1. [Prepare short frames](#0-digital-signal-processing-foundations-recap) of the signal.
2. [Filter](#1-filtering---frequency-selection) the frequencies we want.
3. [Separate](#2-cepstral-analysis) the vocal cords from the mouth.
4. [Compress](#3-discrete-cosine-transform-dct) the numbers.
5. [Measure them the way the ear does](#4-mel-frequency-analysis), which gives the features called MFCCs.
6. [Model the vocal tract](#5-linear-prediction-lpc) with a few coefficients.
7. [Find the pitch](#6-fundamental-frequency-f0-estimation).
8. [Read the envelope](#7-modulation-and-demodulation) of the signal.
9. [Map features to phones](#8-acoustic-model-architectures).

The formulas and drawings use one colour per role: <span class="m-src">red for the source</span> (vocal cords), <span class="m-flt">green for the filter</span> (vocal tract), <span class="m-sig">blue for the signal</span>, <span class="m-wgt">violet for weights</span> we choose or estimate, and <span class="m-res">teal for a computed result</span>.

### What's a Phone

A phone is the smallest segment of sound that a listener, human or machine, can isolate and treat as one unit. The word comes from the Greek phōnḗ, "sound" or "voice". It stays deliberately pre-linguistic, pre-musical, and pre-semantic: it says nothing yet about language, music or meaning. For that reason the term is shared by speech technology, music information retrieval, bioacoustics and forensic audio.

A phone can be represented in several ways. These are the ones in use:

| Representation | What it is | Where it is used |
| -------------- | ---------- | ---------------- |
| **Wavelets** | short oscillations at several resolutions | denoising, compression, transients |
| **Shapelets** | short shapes mined from the data | classification you can interpret |
| **MFCCs, log-mel frames** | perceptual coefficients over 20 to 40 ms | legacy and lightweight systems |
| **CQ-Transform, Gammatone bins** | responses of ear-like filters | music, environmental sound |
| **Learned embeddings** | dense vectors (Wav2Vec 2.0, HuBERT, Audio-ALiBi) | the state of the art for most tasks |
| **Neural codec tokens** | discrete tokens, 50 to 1500 Hz (EnCodec, SoundStream, DAC) | generation, very low bitrate |
| **Sinusoids plus residual** | a parametric model of the wave | voice conversion, music |
{: .wrap }

The phone is neutral. Each domain then builds its own unit on top of it:

- **Phoneme**: a group of phones that a given language treats as the same, and that changes meaning when swapped for another group.
- **Grapheme**: the written symbol or symbols linked to a phoneme.
- **Note**: in music, a phone whose main attribute is a stable pitch.

---

## 0. Digital Signal Processing Foundations Recap

These operations are covered in detail in previous posts. Here is the short version, as used in speech.

A digital signal $$x[n]$$ is the value of sample number $$n$$.

| Operation | Formula | What it tells us |
| --------- | ------- | ---------------- |
| **Convolution** | $$(x*h)[n]=\sum_k x[k]\,h[n-k]$$ | what comes out when $$x$$ goes through a system $$h$$ |
| **Correlation** | $$R_{xx}[k]=\sum_n x[n]\,x[n+k]$$ | how much the signal resembles itself $$k$$ samples later |
| **DFT** | $$X[k]=\sum_n x[n]\,e^{-i2\pi kn/N}$$ | how much of each frequency is in the signal |

- A convolution in time is a multiplication in frequency. The **FFT (Fast Fourier Transform)** uses this to compute it quickly.
- Peaks of the autocorrelation reveal the pitch period.
- In the **DFT (Discrete Fourier Transform)**, the magnitude of $$X[k]$$ says how much of a frequency there is, and the phase says where in time it sits.

### 0.1 Windowing

Speech changes all the time, so we analyse short pieces of it, called frames. Cutting a frame creates abrupt edges. The DFT assumes the frame repeats forever, so these sharp cuts cause **spectral leakage**: energy spreads into neighbouring frequencies where it does not belong.

A **window** fixes this by fading the frame smoothly to zero at both edges. Each window has a main lobe (how wide one pure tone looks) and side lobes (how much of it leaks elsewhere):

| Window | Main lobe | Side lobes | Use it for |
| ------ | --------- | ---------- | ---------- |
| Rectangular | narrowest | highest, -13 dB | best frequency resolution |
| Hann | medium | -31 dB | spectral analysis |
| Hamming | medium | -43 dB | general speech analysis |
| Blackman | widest | lowest, -58 dB | when leakage must be minimal |

A narrow main lobe separates close frequencies better. Low side lobes leak less. You cannot have the best of both.

> For speech, the **Hamming window** is the usual choice: a good balance between resolution and leakage.
{: .prompt-tip }

### 0.2 Short-Time Fourier Transform

The **STFT (Short-Time Fourier Transform)** $$X[m,k]$$ takes the DFT of one windowed frame, slides forward, and repeats. The index $$m$$ is the frame and $$k$$ the frequency. The result, drawn as an image, is the **spectrogram**. For speech, frames last 20 to 30 ms and start every 10 ms.

Long frames give precise frequencies but blur the timing, and short frames do the opposite. This limit is the **time-frequency uncertainty principle**:

$$\Delta t \cdot \Delta f \geq \frac{1}{4\pi}$$

---

## 1. Filtering - Frequency Selection

The first thing we do with the signal is **filtering**: letting some frequencies pass and blocking others, to prepare it for analysis. A frequency is written $$f$$ or $$\nu$$ in hertz, or $$\omega=2\pi f$$ in radians per second.

![Filtering Dark Mode](/assets/img/graphics/post_12/dark/filtre.webp){: .dark }
![Filtering Light Mode](/assets/img/graphics/post_12/light/filtre.webp){: .light }
_Figure 1.0: Effect of classical filters on a signal, in time and in frequency_

The top row is the signal before and after. The bottom row is the **magnitude response** $$\lvert H\rvert$$: the fraction of each frequency that survives, from 1 (all of it) to 0 (none).

### 1.1 Filter Types by Frequency Response

Filters are named after the frequencies they let through. The boundary $$f_c$$ is the **cutoff frequency**.

| Type | Passes | Typical use |
| ---- | ------ | ----------- |
| Low-pass | below $$f_c$$ | reduce hiss, prevent aliasing when sampling |
| High-pass | above $$f_c$$ | remove rumble, DC offset, microphone noise |
| Band-pass | from $$f_1$$ to $$f_2$$ | equalizers, isolating a voice or instrument |
| Band-stop (notch) | all except $$f_1$$ to $$f_2$$ | remove hum, feedback, a resonance |

### 1.2 Filter Design: Magnitude Response Characteristics

The type says **which** frequencies pass. The **design** says **how** the response goes from passing to blocking. No real filter is a vertical wall, so each design gives something up to get something else.

![Filter designs, dark](/assets/img/graphics/post_12/dark/filtredesign.webp){: .dark }
![Filter designs, light](/assets/img/graphics/post_12/light/filtredesign.webp){: .light }
_Figure 1.1: Five filter designs of the same order_

Four words describe a design:

- **Passband ripple**: waves in the region that passes (ideally none).
- **Stopband ripple**: waves in the region that is blocked.
- **Transition bandwidth**: how wide the region between the two is.
- **Rolloff rate**: how fast the attenuation grows inside it.

| Design | Passband | Stopband | Transition | Choose it when |
| ------ | -------- | -------- | ---------- | -------------- |
| Butterworth | flat | flat | moderate | the signal must be distorted as little as possible |
| Bessel | flat | flat | slow | the shape of the wave matters (pulses, audio) |
| Chebyshev I | ripple | flat | sharp | you need a steep cutoff and can accept waves in the passband |
| Chebyshev II | flat | ripple | sharp | the passband must stay clean |
| Elliptic | ripple | ripple | sharpest | the filter order must be as low as possible |
{: .wrap }

Each design is one choice of formula. Write $$\Omega=\omega/\omega_c$$ for the frequency counted in cutoffs, and $$n$$ for the order of the filter:

| Design | Squared magnitude $$\lvert H(j\Omega)\rvert^2$$ |
| ------ | ----------------------------------------------- |
| Butterworth | $$\dfrac{1}{1+\Omega^{2n}}$$ |
| Chebyshev I | $$\dfrac{1}{1+\varepsilon^2 C_n^2(\Omega)}$$ |
| Chebyshev II | $$\dfrac{1}{1+\dfrac{1}{\varepsilon^2 C_n^2(1/\Omega)}}$$ |
| Elliptic | $$\dfrac{1}{1+\varepsilon^2 R_n^2(\xi,\Omega)}$$ |
{: .wrap }

For Chebyshev II, $$\Omega=1$$ marks the start of the stopband, not the cutoff.

Bessel is defined by its transfer function instead, $$H(s)=B_n(0)/B_n(s)$$, because it is built to delay all frequencies almost equally.

<details markdown="1">
<summary>What the symbols mean: ripple factor and the three families of polynomials</summary>

**Ripple factor** $$\varepsilon$$ sets how tall the waves are. With $$R_p$$ the passband ripple in decibels:

$$\varepsilon = \sqrt{10^{R_p/10} - 1}$$

For example, $$\varepsilon = 0.5$$ gives $$R_p \approx 0.97$$ dB.

**Chebyshev polynomial of the first kind** $$C_n(x)$$ oscillates between -1 and 1 while $$\lvert x\rvert \le 1$$, then grows very fast. That is why the ripple stays in one band and the fall is steep:

$$C_n(x)=\begin{cases}\cos(n\arccos x) & \lvert x\rvert\le 1\\ \cosh(n\,\mathrm{arccosh}\,x) & x>1\end{cases}$$

The first ones are $$C_0=1$$, $$C_1=x$$, $$C_2=2x^2-1$$, $$C_3=4x^3-3x$$. See [Chebyshev polynomials](https://en.wikipedia.org/wiki/Chebyshev_polynomials).

**Reverse Bessel polynomial** $$B_n(s)$$:

$$B_n(s)=\sum_{k=0}^{n}\frac{(2n-k)!}{2^{n-k}\,k!\,(n-k)!}\,s^k$$

For example, $$B_1(s)=s+1$$ and $$B_3(s)=s^3+6s^2+15s+15$$. See [Bessel filter](https://en.wikipedia.org/wiki/Bessel_filter) and [Bessel polynomials](https://en.wikipedia.org/wiki/Bessel_polynomials).

**Elliptic rational function** $$R_n(\xi,x)$$ oscillates between -1 and 1 in the passband. In the stopband its magnitude stays above a large minimum value, which is what blocks the signal. The selectivity $$\xi$$ sets how sharp the transition is. See [Jacobi elliptic functions](https://en.wikipedia.org/wiki/Jacobi_elliptic_functions).

</details>

### 1.3 Digital Filter Implementations

A digital filter is a **difference equation**: a rule that computes each output sample from other samples. The question that separates the two families is whether the rule reuses its own past outputs (feedback).

#### 1.3.1 Non-Recursive Filters (FIR)

A **non-recursive filter** uses only the current and past inputs:

$$\class{m-res}{y[n]} = \sum_{k=0}^{M} \class{m-wgt}{b_k}\, \class{m-sig}{x[n-k]}$$

The output is a weighted sum of the last $$M+1$$ inputs, and the $$b_k$$ are the weights. If you feed an impulse (single spike), the output dies after $$M$$ samples, hence the name **finite impulse response**.

#### 1.3.2 Recursive Filters (IIR)

A **recursive filter** also uses its past outputs, weighted by $$a_k$$:

$$\class{m-res}{y[n]} = \sum_{k=0}^{M} \class{m-wgt}{b_k}\, \class{m-sig}{x[n-k]} - \sum_{k=1}^{N} \class{m-wgt}{a_k}\, \class{m-res}{y[n-k]}$$

Because the output feeds back, one spike can ring forever, hence **infinite impulse response**. The feedback creates resonances, which give sharp frequency responses with few coefficients.

| Property | Non-recursive (FIR) | Recursive (IIR) |
| -------- | ------------------- | --------------- |
| Stability | always stable | unstable if a pole leaves the unit circle |
| Order needed for a sharp cutoff | high | low: order 2 can do the work of about 50 FIR taps |
| Phase | can be linear, which keeps the wave shape | delays frequencies differently |
| In speech | pre-emphasis | the LPC vocal tract filter, de-emphasis |
{: .wrap }

> A recursive filter must be checked for stability: all its poles have to lie inside the unit circle of the z-plane.
{: .prompt-warning }

#### 1.3.3 Pre-emphasis Filter

Pre-emphasis is the simplest filter in the speech pipeline. It subtracts from each sample most of the previous one:

$$\class{m-res}{y[n]} = \class{m-sig}{x[n]} - \class{m-wgt}{\alpha}\, \class{m-sig}{x[n-1]}, \qquad \alpha \approx 0.97$$

A slow wave barely changes between two samples, so the subtraction almost cancels it. A fast wave changes a lot, so it survives.

To see this as a formula, we use the **transfer function** $$H(z)$$, where $$z^{-1}$$ stands for "delay by one sample". Setting $$z=e^{i\omega}$$ then gives the response at each frequency:

$$\class{m-flt}{H(z)} = 1-\class{m-wgt}{\alpha}\, z^{-1}$$

$$\class{m-flt}{\lvert H(e^{i\omega})\rvert} = \sqrt{1+\alpha^2-2\alpha\cos\omega}$$

The result rises by about 6 dB each time the frequency doubles.

![Pre-emphasis, dark](/assets/img/graphics/post_12/dark/pre-emphasis-filter.webp){: .dark }
![Pre-emphasis, light](/assets/img/graphics/post_12/light/pre-emphasis-filter.webp){: .light }
_Figure 1.2: Pre-emphasis gain for three values of α_

#### 1.3.4 Why Pre-emphasis?

The vocal cords produce much less energy at high frequencies than at low ones, about 20 dB less each time the frequency is multiplied by ten. Pre-emphasis compensates, so that the high resonances of the mouth count in the analysis. Without it, low frequencies would dominate the MFCCs.

### 1.4 Common Filter Artifacts and Phenomena

Filters also leave traces of their own. These are the ones to recognise:

| Artifact | Cause | What you see | What to do |
| -------- | ----- | ------------ | ---------- |
| Gibbs phenomenon | ideal brick-wall filter | about 9% overshoot and lasting ringing | gradual transitions, window functions |
| Ringing | sharp cutoff | oscillation near sudden changes | lower order, Butterworth |
| Passband ripple | Chebyshev I, Elliptic | amplitude varies where it should not | Butterworth or Chebyshev II |
| Stopband ripple | Chebyshev II, Elliptic | some blocked content leaks through | higher order, Butterworth or Chebyshev I |
| Phase distortion | recursive filters | frequencies delayed differently | linear-phase FIR, or Bessel |
| Pre-ringing | symmetric or non-causal filters | oscillation before a sudden change | fine offline; minimum phase for real time |
{: .wrap }

---

## 2. Cepstral Analysis

Speech has two authors. The **excitation source**, the vocal cords, sends a train of pulses. The **vocal tract**, the throat and mouth, shapes each pulse. Recognising a sound needs the mouth, and recognising the pitch needs the cords, so we want to separate them. The **cepstrum** does this.

![Source and filter in time, dark](/assets/img/graphics/post_12/dark/cepstrum_time.webp){: .dark }
![Source and filter in time, light](/assets/img/graphics/post_12/light/cepstrum_time.webp){: .light }
_Figure 2.0: Source and filter in time_

### 2.1 Homomorphic Deconvolution

In time, the speech is the source convolved with the filter, which is hard to undo:

$$\class{m-sig}{s[n]} = \class{m-src}{e[n]} * \class{m-flt}{h[n]}$$

In frequency, the convolution becomes a product:

$$\class{m-sig}{S(f)} = \class{m-src}{E(f)}\cdot \class{m-flt}{H(f)}$$

![Source and filter in frequency, dark](/assets/img/graphics/post_12/dark/cepstrum_frequency.webp){: .dark }
![Source and filter in frequency, light](/assets/img/graphics/post_12/light/cepstrum_frequency.webp){: .light }
_Figure 2.1: Source and filter in frequency_

Take log, and the product becomes a sum, which we know how to separate:

$$\class{m-sig}{\log\lvert S\rvert} = \class{m-src}{\log\lvert E\rvert} + \class{m-flt}{\log\lvert H\rvert}$$

The **cepstrum** is the inverse DFT of this log magnitude spectrum:

$$\class{m-res}{c[n]} = \mathcal{F}^{-1}\{\class{m-sig}{\log\lvert S[k]\rvert}\}$$

"Homomorphic" means exactly this: an operation that turns convolution into addition.

### 2.2 Quefrency Domain

The horizontal axis of the cepstrum is called **quefrency**. It is measured in time (samples or milliseconds) but it describes how fast the spectrum changes. "Cepstrum" and "quefrency" are "spectrum" and "frequency" with letters moved around, because we are analyzing the spectrum of a spectrum.

- **Low quefrency**: slow variations of the spectrum. This is the vocal tract and its resonances, the **formants**.
- **High quefrency**: fast variations. These are the pitch harmonics.

### 2.3 Liftering

Filtering in the cepstrum is called **liftering**. We multiply by a window $$l[n]$$ that keeps only low quefrencies:

$$\class{m-flt}{\hat{c}[n]} = \class{m-res}{c[n]}\cdot \class{m-wgt}{l[n]}$$

![Cepstrum and liftering, dark](/assets/img/graphics/post_12/dark/cepstrum_quefrency.webp){: .dark }
![Cepstrum and liftering, light](/assets/img/graphics/post_12/light/cepstrum_quefrency.webp){: .light }
_Figure 2.2: Cepstrum and liftering_

What remains is the shape of the vocal tract without the pitch, so the result depends much less on how high or low the speaker talks. This is the basis of speaker-independent recognition.

**Connection to MFCCs:** they are cepstral coefficients computed on a spectrum that has first been bent to match human hearing. The next two sections build the two pieces needed: the transform, then the hearing scale.

---

## 3. Discrete Cosine Transform (DCT)

The **DCT (Discrete Cosine Transform)** is a cousin of the Fourier transform that uses only cosines, so its result is real. We need it because MFCCs are _defined_ as the DCT of log-mel energies.

### 3.1 Definition (DCT-II)

$$\class{m-res}{C[k]} = \sum_{n=0}^{N-1} \class{m-sig}{x[n]}\,\cos\left(\frac{\pi k(2n+1)}{2N}\right)$$

Each $$C[k]$$ measures how much the input looks like a cosine that makes $$k$$ half-turns across it.

### 3.2 Why the DCT Is Used

Neighbouring energies in a speech spectrum move together: they are correlated. The DCT turns them into a shorter and less redundant list.

- **Energy compaction**: most of the information ends up in the first few coefficients.
- **Decorrelation**: it comes close to the Karhunen-Loève transform, the best possible one, for short speech spectra.
- **Real-valued output**: no complex numbers.

| Property | DFT | DCT |
| -------- | --- | --- |
| Output | complex | real |
| Assumed beyond the frame | repeats | mirrors |
| Compaction | good | better |

---

## 4. Mel-Frequency Analysis

So far every frequency counts the same, but the ear does not work that way. So we first bend the frequency axis to the **mel scale**, and only then apply the DCT. The result is the **MFCCs (Mel-Frequency Cepstral Coefficients)**.

### 4.1 The Origin of "Mel"

The word _mel_, from _melody_, was introduced by Stevens, Volkmann and Newman (1937) in early studies of pitch perception.

### 4.2 Why We Need the Mel Scale

We hear low frequencies finely and high frequencies coarsely:

- from **100 Hz to 200 Hz** sounds like a large jump;
- from **5000 Hz to 5100 Hz** is barely noticed.

The mel scale stretches the low frequencies and squeezes the high ones, so that equal steps sound equal.

### 4.3 Mel Scale Formulas

From hertz $$f$$ to mel $$m$$, and back:

$$m = 2595\,\log_{10}\left(1+\frac{f}{700}\right)$$

$$f = 700\left(10^{m/2595}-1\right)$$

The same pair with the natural logarithm is $$m = 1127\ln(1+f/700)$$ and $$f = 700\,(e^{m/1127}-1)$$.

![Mel scale, dark](/assets/img/graphics/post_12/dark/frequency-to-mel.webp){: .dark }
![Mel scale, light](/assets/img/graphics/post_12/light/frequency-to-mel.webp){: .light }
_Figure 3.0: The same 1000 Hz step, low and high on the mel curve_

### 4.4 Mel Filterbank

We place triangular filters at equal distances **in mel**, so in hertz they are narrow at the bottom and wide at the top. Filter number $$m$$ rises from the centre of its left neighbour, peaks at its own centre $$f[m]$$, and falls to the centre of its right neighbour:

$$H_m[k]=\begin{cases}
\dfrac{k-f[m-1]}{f[m]-f[m-1]} & f[m-1]\le k<f[m]\\[2ex]
\dfrac{f[m+1]-k}{f[m+1]-f[m]} & f[m]\le k<f[m+1]\\[2ex]
0 & \text{elsewhere}
\end{cases}$$

Here $$k$$ is a DFT frequency index, and $$f[m]$$ is the index closest to the centre of filter $$m$$.

### 4.5 MFCC Processing Pipeline

The whole computation is five steps on one windowed frame $$x[n]$$ of $$N$$ samples.

**Step 1, Fourier transform.** Go from time to frequency:

$$\class{m-sig}{X[k]} = \sum_{n=0}^{N-1} \class{m-sig}{x[n]}\,e^{-j\frac{2\pi}{N}kn},\qquad k=0,\dots,N-1$$

**Step 2, power spectrum.** Drop the phase and keep the energy:

$$\class{m-sig}{P[k]} = \class{m-sig}{\lvert X[k]\rvert^2}$$

**Step 3, mel filterbank.** Each of the $$M$$ triangles adds up the energy under it:

$$\class{m-res}{E_m} = \sum_{k=0}^{N/2} \class{m-sig}{P[k]}\,\class{m-flt}{H_m[k]},\qquad m=1,\dots,M$$

This takes $$N/2+1$$ frequency values down to $$M$$ band energies.

**Step 4, logarithm.** Loudness is perceived roughly logarithmically, and the logarithm also turns products into sums, as in the cepstrum:

$$\class{m-res}{\tilde{E}_m} = \log \class{m-res}{E_m}$$

**Step 5, DCT.** Decorrelate the band energies and keep the first $$L$$ coefficients:

$$\class{m-res}{c_i} = \sum_{m=1}^{M}\class{m-res}{\tilde{E}_m}\,\cos\left(\frac{\pi i\,(m-0.5)}{M}\right),\qquad i=0,\dots,L-1$$

In one sentence: **MFCCs are the DCT of log-mel filterbank energies**.

### 4.6 MFCC Mapping (Operator Form)

The same five steps, written as functions applied one after the other, from right to left:

$$\mathbf{c} = \big(\class{m-wgt}{\mathcal{D}}\circ\class{m-res}{\log}\circ\class{m-flt}{\mathcal{H}}\circ\class{m-sig}{\lvert\mathcal{F}\rvert^2}\big)(x)$$

| Symbol | Operation |
| ------ | --------- |
| $$\mathcal{F}$$ | Fourier transform |
| $$\lvert\cdot\rvert^2$$ | power spectrum |
| $$\mathcal{H}$$ | mel filterbank, a linear map $$\mathbb{R}^{N/2+1}\to\mathbb{R}^{M}$$ |
| $$\log$$ | logarithmic compression |
| $$\mathcal{D}$$ | discrete cosine transform |

The figure below shows $$\mathcal{H}$$: each triangle is one row of this matrix, and says how much each frequency contributes to one band.

![Mel filterbank, dark](/assets/img/graphics/post_12/dark/mfcc.webp){: .dark }
![Mel filterbank, light](/assets/img/graphics/post_12/light/mfcc.webp){: .light }
_Figure 3.1: The mel filterbank_

Why triangles that overlap, and not separate blocks? In voice analysis, for example when assessing how stable the formants are, a small movement of the mouth moves a spectral peak slightly. With hard blocks the peak would jump from one band to the next, and the features would jump with it. Triangles share the energy between neighbours in proportion, so the features move smoothly and stay comparable across repetitions by the same speaker.

### 4.7 Dynamic Features

MFCCs describe one frame. Speech is movement, so we also give the model how each coefficient changes, estimated by a regression over $$N$$ frames on each side of frame $$t$$:

$$\Delta c_t = \frac{\sum_{n=1}^{N} n\,(c_{t+n}-c_{t-n})}{2\sum_{n=1}^{N} n^2}$$

Applying the same formula to the deltas gives the delta-deltas. The standard feature vector has **39 numbers**: 13 MFCCs, 13 deltas and 13 delta-deltas.

---

## 5. Linear Prediction (LPC)

Speech is usually sampled at 8 to 16 kHz. Even at 8 kHz that is 480,000 samples per minute, which is a lot to store or transmit. **LPC (Linear Predictive Coding)** replaces each frame of samples with only 10 to 20 coefficients, by using the fact that speech is predictable.

MFCCs describe the shape of the spectrum through filterbanks. LPC models how the sound is produced: the vocal tract as a filter.

### 5.1 The Prediction Framework

The shape of the mouth cannot change instantly, so neighbouring samples are related. LPC predicts each sample from the $$p$$ previous ones:

$$\class{m-res}{\hat{s}[n]} = \sum_{k=1}^{p}\class{m-wgt}{\alpha_k}\, \class{m-sig}{s[n-k]}$$

What the prediction misses is the **prediction error**:

$$\class{m-src}{e[n]} = \class{m-sig}{s[n]}-\class{m-res}{\hat{s}[n]} = \class{m-sig}{s[n]}-\sum_{k=1}^{p}\class{m-wgt}{\alpha_k}\, \class{m-sig}{s[n-k]}$$

The error is red like the source on purpose: once the effect of the vocal tract is predicted away, what remains is close to the excitation. If the error is small, the coefficients $$\alpha_k$$ describe the signal well, and we can store them instead of the samples.

### 5.2 The Source-Filter Model

The coefficients have a physical meaning. In the source-filter theory, the vocal tract is a resonant tube that filters an excitation: regular pulses for voiced sounds, noise for unvoiced ones. LPC writes this tube as an **all-pole filter** with gain $$G$$:

$$\class{m-flt}{H(z)} = \frac{G}{1-\sum_{k=1}^{p}\class{m-wgt}{\alpha_k} z^{-k}} = \frac{G}{\class{m-flt}{A(z)}}$$

$$A(z)$$ is the **inverse filter**: applied to speech, it gives back the error. The poles of $$H(z)$$ are the **formants**, the resonances that identify a vowel. This is why LPC works so well on speech: the model has the same structure as the thing that produced the sound.

### 5.3 Coefficient Estimation via Error Minimization

We choose the $$\alpha_k$$ that make the total squared error over a frame as small as possible:

$$E = \sum_n \class{m-src}{e^2[n]} = \sum_n\left(\class{m-sig}{s[n]}-\sum_{k=1}^{p}\class{m-wgt}{\alpha_k} \class{m-sig}{s[n-k]}\right)^2$$

This is a least squares regression of each sample on its $$p$$ predecessors. Setting the derivatives to zero gives the **normal equations**:

$$\sum_{k=1}^{p}\alpha_k\,\phi(i,k) = \phi(i,0),\qquad i=1,\dots,p$$

where $$\phi(i,k)=\sum_n s[n-i]\,s[n-k]$$ correlates two shifted copies of the signal. In their autocorrelation form they are called the **Yule-Walker equations**: $$p$$ linear equations with $$p$$ unknowns. Solving them directly costs $$O(p^3)$$, too slow to do for every frame in real time.

{% include embed/youtube.html id='1230arWETzY' %}

### 5.4 Efficient Solution: Levinson-Durbin Algorithm

With the autocorrelation $$R[k]$$, the matrix of the system is **Toeplitz**: it has the same value along each diagonal. The Levinson-Durbin algorithm uses this to solve it in $$O(p^2)$$. It builds the predictor of order $$i$$ from the one of order $$i-1$$.

Start with $$E^{(0)}=R[0]$$. Then, for $$i=1,\dots,p$$:

**1. Reflection coefficient** (also called PARCOR), the new information brought by lag $$i$$:

$$k_i = \frac{R[i]-\sum_{j=1}^{i-1}\alpha_j^{(i-1)}R[i-j]}{E^{(i-1)}}$$

**2. Update the coefficients**:

$$\alpha_i^{(i)}=k_i$$

$$\alpha_j^{(i)}=\alpha_j^{(i-1)}-k_i\,\alpha_{i-j}^{(i-1)},\quad j=1,\dots,i-1$$

**3. Update the error**:

$$E^{(i)}=(1-k_i^2)\,E^{(i-1)}$$

What this gives us:

- The $$k_i$$ correspond to reflections inside a tube model of the vocal tract.
- If $$\lvert k_i\rvert<1$$ for every $$i$$, the filter is stable (minimum phase). Valid autocorrelation values guarantee it.
- The error can only decrease as the order grows.

### 5.5 Implementation Methods

There are two ways to build the correlations.

The **autocorrelation method** first applies a window $$w$$ (usually Hamming) to the frame that starts at sample $$n$$, then computes the autocorrelation of its $$L$$ samples, then runs Levinson-Durbin:

$$s_w[m]=s[n+m]\,w[m]$$

$$R[k]=\sum_{m=0}^{L-1-k}s_w[m]\,s_w[m+k]$$

The **covariance method** uses no window. It analyses the interval $$[0,L-1]$$ and reaches back to the $$p$$ samples before it. The matrix is symmetric but not Toeplitz, so it is solved with a Cholesky decomposition.

| | Autocorrelation | Covariance |
| --- | --- | --- |
| Stability | guaranteed | not guaranteed |
| Cost | $$O(p^2)$$ | $$O(p^3)$$ |
| Frame edges | window distorts them | only real samples are used |
| Fit of the spectrum | good, needs a well chosen window | better |

### 5.6 Model Gain and Spectral Properties

The gain matches the energy of the model to the energy left after prediction:

$$G^2 = E^{(p)} = R[0]-\sum_{k=1}^{p}\alpha_k R[k]$$

The spectrum described by the model is:

$$\lvert H(e^{j\omega})\rvert^2 = \frac{G^2}{\lvert A(e^{j\omega})\rvert^2} = \frac{G^2}{\left\lvert 1-\sum_{k=1}^{p}\alpha_k e^{-j\omega k}\right\rvert^2}$$

Minimizing the prediction error is the same as minimizing, over all frequencies, the ratio between the real spectrum and the model:

$$E = \frac{G^2}{2\pi}\int_{-\pi}^{\pi}\frac{\lvert S(e^{j\omega})\rvert^2}{\lvert H(e^{j\omega})\rvert^2}\,d\omega$$

A ratio is largest where the model is below the signal at a peak, so **LPC fits the peaks (formants) closely and smooths over the valleys**. That matches hearing: formants carry most of the phonetic information.

### 5.7 Applications and Summary

LPC is used in telephone voice codecs such as G.729, speech synthesis, voice morphing and clinical speech analysis. It compresses strongly with little loss of quality. The order $$p$$ is usually between 8 and 16: a higher order resolves the spectrum better and costs more.

---

## 6. Fundamental Frequency (F0) Estimation

So far we described the vocal tract. The other half is the source. The **fundamental frequency** $$F_0$$ is how often the vocal cords open and close each second during voiced speech, and we hear it as pitch. It carries intonation, stress and emotion.

All methods look for the same thing, the **pitch period** $$T_0$$, the number of samples after which the signal repeats. With the sampling frequency $$f_s$$:

$$\class{m-src}{F_0} = \frac{f_s}{\class{m-src}{T_0}}$$

### 6.1 Autocorrelation Method

A periodic signal resembles itself when delayed by one period. So we compare it with delayed copies:

$$\class{m-res}{R[k]} = \sum_n \class{m-sig}{x[n]}\,\class{m-sig}{x[n+k]}$$

The first large peak of $$R[k]$$ after $$k=0$$ is at $$k=T_0$$.

- Simple, in the time domain, and good on clean voiced speech.
- Prone to **octave errors**: finding twice or half the true pitch.
- Noise and irregular voice blur the peak.

### 6.2 Cepstral Method

The harmonics of the source are fast ripples in the log spectrum, so they appear as one peak in the cepstrum, at high quefrency:

$$\class{m-res}{c[n]} = \mathcal{F}^{-1}\{\class{m-sig}{\log\lvert X(f)\rvert}\}$$

The position of that peak is $$T_0$$.

- Separates the source from the vocal tract.
- Handles noise and complex speech better than plain autocorrelation.
- Costs two transforms and a logarithm.

Real speech is neither perfectly periodic nor stable, so several more robust methods exist. Three common ones are RAPT, YAAPT and DIO.

### 6.3 RAPT (Robust Algorithm for Pitch Tracking)

RAPT uses the **normalized autocorrelation**, which does not depend on how loud the signal is:

$$r(\tau) = \frac{\sum_n x[n]\,x[n+\tau]}{\sqrt{\sum_n x^2[n]\,\sum_n x^2[n+\tau]}}$$

Its peaks give several candidates per frame. **Dynamic programming** then picks one per frame so that the pitch does not jump from frame to frame, and a correlation threshold decides whether the frame is voiced at all.

It is stable and well understood, but octave errors appear when higher harmonics dominate or the noise is strong.

### 6.4 YAAPT (Yet Another Algorithm for Pitch Tracking)

YAAPT combines evidence from time and from frequency. Schematically, it picks the frequency with the best weighted score:

$$F_0 = \arg\max_f\big(w_t\,C_{\text{time}}(f) + w_f\,C_{\text{freq}}(f)\big)$$

It also uses spectral peaks and energy to decide voicing, and dynamic programming for continuity. It makes fewer octave errors than RAPT and costs more.

### 6.5 DIO (Distributed Inline-filter Operation)

DIO belongs to the WORLD vocoder and is built for speed. It filters the signal with several low-pass filters. In each filtered version it measures the intervals between zero crossings and peaks, which gives one candidate. It keeps the candidate whose intervals agree best with each other.

It detects voiced and unvoiced boundaries well and is often refined by a second algorithm, **StoneMask**. It is common in TTS (text to speech) and voice conversion.

### 6.6 Typical Ranges

| Speaker | $$F_0$$ |
| ------- | ------- |
| Male | 80 to 200 Hz |
| Female | 150 to 350 Hz |
| Child | 200 to 500 Hz |

---

## 7. Modulation and Demodulation

Speech can also be seen as a slow **envelope** riding on a fast **carrier**: the envelope is how the loudness of a band changes, the carrier is the oscillation inside it. Separating the two gives another view of the signal, close to how the auditory system processes it.

![AM and FM signals, dark](/assets/img/graphics/post_12/dark/amfm.webp){: .dark }
![AM and FM signals, light](/assets/img/graphics/post_12/light/amfm.webp){: .light }
_Figure 4.0: A signal, carried by amplitude (AM) and by frequency (FM)_

### 7.1 Amplitude Modulation

A slow signal $$x(t)$$ multiplies a fast cosine of frequency $$f_c$$:

$$\class{m-sig}{y(t)} = \class{m-res}{x(t)}\cos(2\pi f_c t)$$

The envelope of $$y$$ is $$\lvert x(t)\rvert$$.

### 7.2 Hilbert Transform and Analytic Signal

To recover the envelope from a real signal, we first build a copy of it shifted by a quarter of a period. This is the **Hilbert transform**:

$$\hat{x}(t) = \mathcal{H}\{x(t)\} = \frac{1}{\pi}\,\text{P.V.}\int_{-\infty}^{\infty}\frac{x(\tau)}{t-\tau}\,d\tau$$

P.V. means the principal value: the integral is taken symmetrically around $$\tau=t$$, where it would otherwise blow up.

{% include embed/youtube.html id='_dBNed8D3WY' %}

The signal and its copy form the **analytic signal**, a point turning in the complex plane:

$$\class{m-res}{z(t)} = \class{m-sig}{x(t)} + i\,\class{m-flt}{\hat{x}(t)}$$

Its length is the **instantaneous amplitude** $$A(t)=\lvert z(t)\rvert$$. The speed at which its angle $$\phi(t)$$ turns is the **instantaneous frequency**:

$$f(t) = \frac{1}{2\pi}\frac{d\phi(t)}{dt}$$

### 7.3 Applications in Speech

- Envelope features for ASR.
- $$F_0$$ estimation from the instantaneous frequency.
- Modulation spectrum analysis.

---

## 8. Acoustic Model Architectures

We now have features for every frame. The acoustic model maps this sequence of features to a sequence of phonemes. There are two main approaches.

### 8.1 Hidden Markov Models (HMMs) {#hidden-markov-models-hmms}

An **HMM (Hidden Markov Model)** is a statistical model that moves between hidden states, and each state produces observable outputs with some probability. In speech, the hidden states are parts of phonemes and the observations are the acoustic features.

- Each phoneme is a sequence of states, typically 3: onset, middle, offset.
- **Transition probabilities** model how long each state lasts.
- **Emission probabilities** say how likely the features are in each state. A **GMM (Gaussian Mixture Model)**, a weighted sum of bell curves, provides them.

HMMs are interpretable and handle sequences of any length. The GMMs usually assume the features are independent, which limits what they can model.

### 8.2 Deep Neural Networks (DNNs)

A **DNN (Deep Neural Network)** is a neural network with several hidden layers.

| Era | Architecture | What changed |
| --- | ------------ | ------------ |
| 2012+ | DNN-HMM hybrid | a DNN replaces the GMM for emission probabilities |
| 2015+ | LSTM, GRU | recurrent networks trained with the CTC (Connectionist Temporal Classification) loss |
| 2017+ | Transformer | attention, parallel training |
| 2020+ | Self-supervised | representations learned before any labels |
{: .wrap }

### 8.3 Modern Approach: Self-Supervised Speech Embeddings

MFCCs are designed by hand. Modern systems learn their representation directly from raw audio. The output is an **embedding**: a dense vector that captures phonetic, speaker and linguistic information.

| Model | How it learns |
| ----- | ------------- |
| **Wav2Vec 2.0** (Meta, 2020) | predicts masked parts of 60,000 hours of unlabeled speech, then is fine-tuned on a small labeled set |
| **HuBERT** (Hidden-Unit BERT) | the same idea, with pseudo-labels from clustering done beforehand |
| **Whisper** (OpenAI, 2022) | not self-supervised: trained on 680,000 hours of weakly labeled audio |
{: .wrap }

Further reading: [Wav2Vec 2.0, a self-supervised learning technique](https://www.geeksforgeeks.org/nlp/wav2vec2-self-a-supervised-learning-technique-for-speech-representations/).

> Wav2Vec 2.0 reaches strong recognition results with only 10 minutes of labeled data, where older systems needed thousands of hours.
{: .prompt-info }

> Whisper is useful in real applications: it is robust to accents, noise and technical language, and identifies the language by itself.
{: .prompt-tip }

These embeddings can replace MFCCs or be added to them:

```
Traditional: Audio → MFCCs → Acoustic Model → Text
Modern:      Audio → Wav2Vec/Whisper → Fine-tuning → Text
```

**Why embeddings work:** pre-training on large amounts of unlabeled audio learns general properties of speech. Fine-tuning then only has to adapt them to a task, which takes few labels.

### 8.4 Example: LSTM Acoustic Model

The model below takes a sequence of 39-number frames and returns, for each frame, a probability for each of 40 English phonemes.

```python
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras import Input, Model

def build_acoustic_model(num_features, num_hidden, num_phonemes):
    input_features = Input(shape=(None, num_features))
    x = LSTM(num_hidden, return_sequences=True)(input_features)
    output_phonemes = Dense(num_phonemes, activation='softmax')(x)
    model = Model(inputs=input_features, outputs=output_phonemes)
    return model

# Typical configuration
num_features = 39   # 13 MFCCs + 13 deltas + 13 delta-deltas
num_hidden = 256    # LSTM units
num_phonemes = 40   # English phoneme set

model = build_acoustic_model(num_features, num_hidden, num_phonemes)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

| | Shape | Content |
| --- | --- | --- |
| Input | (batch, time_steps, 39) | a sequence of MFCC frames |
| Output | (batch, time_steps, 40) | phoneme probabilities per frame |
