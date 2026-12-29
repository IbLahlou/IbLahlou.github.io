---
title: "From LLM to AI Agent Loops, Part 1: Reading a Model's Name"
description: "Read a model name piece by piece, then meet the agents built on it: voice, visual, and the small models inside."
date: 2026-12-27 12:00:00 +0000
categories:
  - GenAI
  - LLM
tags:
  - llm
  - mixture-of-experts
  - post-training
  - quantization
audio: /assets/audio/llm-to-agent-loops-part-1.mp3
math: true
pin: true
mermaid: true
image:
  path: /assets/img/panels/panel20@4x.webp
---
# Introduction

`Qwen3-30B-A3B-Instruct-2507-abliterated-Q4_K_M.gguf`

This is the file name of a model. It says who made the model, how big it is, how it was trained, what was changed afterwards and how it is stored. Nobody checks these names, so confirm them in the model card, the page where the author describes the model.

In 2018 a name was short: `bert-base-uncased` is the BERT model, in its base size, ignoring capital letters. Names grew as models were trained in several steps, came in many sizes, and, from 2023, were published for anyone to change.

The [last post]({% post_url 2026-12-26-text-embeddings-and-retrieval-foundations %}) ended with a system that finds the answer to *"How do I reset my password?"*. Here we want a model that can also do the reset. We read the name part by part, then see what an agent is.

> **Shortcut.** The whole post in seven lines:
>
> - `Qwen3`: the family. It tells you the maker and the licence.
> - `30B-A3B`: 30 billion weights to load, 3 billion used per token.
> - `Instruct`: it was trained to answer requests.
> - `2507`: released in July 2025.
> - `abliterated`: edited to refuse less. Keep it away from user accounts.
> - `Q4_K_M.gguf`: about 4 to 5 bits per weight, a 17.3 GiB file for llama.cpp.
> - An **agent** is a model in a loop that calls your functions. Start with fixed code if it is enough.
{: .prompt-info }

---

## 1. Family and Licence: `Qwen3`

`Qwen3` is a family of large language models (LLMs), the models that predict text. The family tells you who made the model and which licence applies, so what you are allowed to do with it.

| Kind | You get | Example |
| --- | --- | --- |
| [Open source AI](https://opensource.org/ai/open-source-ai-definition) | the right to use, study, modify and share it, with what is needed to modify it: weights, code and information about the data | few models |
| Open weights | the weights, under a standard or a custom licence | Qwen3 and `gpt-oss` (Apache 2.0), Llama 3.3 (custom) |
| Commercial API (application programming interface) | answers, not weights | hosted models |

**Weights** are the numbers a model learns in training. If you have the weights, you can run the model on your machine and change it. Through an API you send your data to someone else, who can change the model.

---

## 2. Size and Mixture of Experts: `30B-A3B`

The model has about **30 billion** weights and uses about **3 billion** of them for each token. This design is called a **mixture of experts (MoE)**.

A **token** is the unit a model reads and writes: a word, part of a word, or a punctuation mark. The model turns each token into a vector, a list of 2048 numbers, and passes it through 48 **layers**. Each layer has two parts: **attention**, which lets a token look at the other tokens, and a **feed-forward block**, a small neural network. In this model the feed-forward block is replaced by 128 small networks, the **experts**. A **router** picks 8 of them for each token.

### One token through one layer

A **dense** model sends every token through one large feed-forward network. A mixture of experts splits that network into many smaller ones and runs only a few per token, so the model can hold many more weights than it computes with.

#### Which expert responds

The [OLMoE paper](https://arxiv.org/abs/2409.02060) measured this on an open model with 64 experts per layer and 8 run per token. In its 7th layer, some experts take most of the occurrences of particular words:

![Three experts of OLMoE, with the input words that go to each and the words it helps predict](/assets/img/graphics/post_20/gray/experts_dark.webp){: .dark }
![Three experts of OLMoE, with the input words that go to each and the words it helps predict](/assets/img/graphics/post_20/gray/experts_light.webp){: .light }

Not every expert is this easy to read, and the specialisation is by **vocabulary** more than by subject. The [Mixtral paper](https://arxiv.org/abs/2401.04088) found no obvious pattern by topic.

#### What is computed

The same model reads two sentences. It has 6 experts and keeps 2. The expert names and numbers are made up; the steps follow [Mixtral's code](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mixtral/modeling_mixtral.py).

![Two sentences go through the same router, and a different pair of the six experts runs for each](/assets/img/graphics/post_20/gray/moe_example_dark.webp){: .dark }
![Two sentences go through the same router, and a different pair of the six experts runs for each](/assets/img/graphics/post_20/gray/moe_example_light.webp){: .light }

The layer, as one formula:

$$
y=\sum_{i\in T}\frac{p_i}{\sum_{j\in T}p_j}\;D_i\Big(\mathrm{SiLU}(G_i\,x)\odot(U_i\,x)\Big),\qquad p=\mathrm{softmax}(W_g\,x),\quad T=\mathrm{top}_k(p)
$$

And from the last layer to the next token $v$:

$$
P(v)=\mathrm{softmax}_v\Big(M\;\mathrm{RMSNorm}(r+y)\Big),\qquad x=\mathrm{RMSNorm}(r)
$$

$r$ is the token's vector when it reaches the block, and $\mathrm{RMSNorm}$ rescales a vector to a standard size. $W_g$ is the router, $p_i$ the score of expert $i$, and $T$ the set of the $k$ best. $G_i$, $U_i$ and $D_i$ are the three matrices of expert $i$, $\mathrm{SiLU}$ is a non-linear function and $\odot$ multiplies number by number. $M$ has one row per token of the vocabulary. Qwen3-30B-A3B has 128 experts and $k=8$. The output **jumps** when one expert replaces another in $T$.

<details markdown="1">
<summary>Formula</summary>

Five symbols are enough:

| $d$ | $m$ | $n$ | $k$ | $L$ |
| --- | --- | --- | --- | --- |
| token vector length, 2048 | width inside an expert, 768 | experts per layer, 128 | experts picked, 8 | layers, 48 |

In one layer, for a token vector $x$:

$$
s=W_g\,x,\qquad w=\mathrm{softmax}\big(\mathrm{top}_k(s)\big),\qquad y=\sum_{i\in\mathrm{top}_k}w_i\,E_i(x)
$$

$$
E_i(x)=D_i\big(\mathrm{SiLU}(G_i\,x)\odot(U_i\,x)\big),\qquad G_i,U_i\in\mathbb{R}^{m\times d},\ D_i\in\mathbb{R}^{d\times m}
$$

$W_g$ is the router, $\mathrm{SiLU}$ a non-linear function, and $\odot$ multiplies number by number.

</details>

### Counting the weights

About 1.5 billion weights are used by every token. The rest is in the experts, and only 8 of 128 run in each layer. So 30.5 billion weights are loaded (`30B`) and 3.3 billion are used per token (`A3B`, rounded), as [Qwen's page](https://huggingface.co/Qwen/Qwen3-30B-A3B) says.


<details markdown="1">
<summary>Formula</summary>

Call $d$ the length of a token vector, $m$ the width inside an expert, $n$ the experts per layer, $k$ the experts picked and $L$ the number of layers. An expert has $3dm$ weights. Call $P_0$ the weights every token goes through: attention, routers, normalisation and the two tables that turn tokens into vectors and back. Then:

$$
N_{\text{all}}=P_0+3dm\,n\,L,\qquad N_{\text{used}}=P_0+3dm\,k\,L
$$

Here $d=2048$, $m=768$, $n=128$, $k=8$, $L=48$ and $P_0\approx1.5$ billion. $P_0$ counts the token tables whole, although one token reads only one row of the first.

</details>

### Types of mixture of experts

| Type | Experts run for one token | Example |
| --- | --- | --- |
| Soft | all of them, so no computation is saved | early mixtures of experts |
| Top-1 | the single best one | [Switch Transformer](https://arxiv.org/abs/2101.03961) |
| Top-k | the best few | [Mixtral](https://arxiv.org/abs/2401.04088) (2 of 8), Qwen3 (8 of 128) |
| Shared and picked | one expert that always runs, plus the best few | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (1 shared, 8 of 256) |

So a mixture of experts saves **computation**, not **memory**. The next token may pick any expert, so all 30.5 billion weights must be loaded. Some can stay in ordinary memory instead of the graphics card, but that is slower.

> **Tip.** Storing the weights with fewer bits (quantization, section 5) helps the experts fit in memory. The router is small, $2048\times128$ weights per layer, so you can keep it at full precision. If you add LoRA (section 4) to every expert, you add it 128 times, so start with the attention layers.
{: .prompt-tip }

Other words about size: `8x7B` means 8 experts, each the size of the feed-forward part of a 7 billion model. The total is below 56 billion because the other parts are shared. `128K` or `1M` is the context length, the number of tokens the model can read at once. `Mini`, `Pro`, `Flash` or `Turbo` are chosen by the seller and have no fixed meaning.

---

## 3. Training Stages: `Base`, `Instruct`, `Thinking`

A model is trained in several stages, and the name often says where it stopped. Each stage changes which next token the model finds likely.

1. **Pretraining.** The model learns to predict the next token on a very large amount of text. The result is called `Base`. It continues a text and does not reliably answer a question.
2. **Supervised fine-tuning (SFT).** The model learns from example conversations to answer requests.
3. **Preference training.** People, or another model, say which of two answers is better. With Reinforcement Learning from Human Feedback (**RLHF**), a second model learns to score answers from these choices, and the model is trained to get high scores. Direct Preference Optimization (**DPO**) trains on the pairs without the second model.
4. **Reinforcement learning with verifiable rewards (RLVR).** A program checks each answer, for example by running tests on code. Answers that pass become more likely.

![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_dark.webp){: .dark }
![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_light.webp){: .light }

The figure shows preference training with invented numbers: the outlines are before, the filled bars after. **Part 2** explains how this works.

| In the name | What it tells you |
| --- | --- |
| `Base`, `pt` | usually pretraining only: expect to give it examples or fine-tune it |
| `Instruct`, `Chat`, `it` | follows requests: what you usually want |
| `Thinking`, `Reasoning`, `R1` | spends extra tokens reasoning before it answers, sometimes hidden: often slower, not always better |
| `Coder`, `Math` | specialized on one domain |
| `FIM` (fill in the middle) | completes a gap between two pieces of code |
| `Guard` | classifies text as safe or unsafe |
| `VL` (vision-language), `Audio`, `Omni` | takes images or sound as well as text |
| `Embedding`, `Reranker` | returns vectors or relevance scores, not answers |

`2507` is the release date, July 2025. `v0.1` is a version number. `Preview` and `Exp` mean the model may be replaced or removed.

---

## 4. Model Edits: `LoRA`, `merge`, `distill`, `abliterated`

The graphs in this section are computed on toy data.

These words are usually added by someone other than the maker. The edited model behaves differently, so check who edited it.

| In the name | What was done | Training? | File size | Main risk |
| --- | --- | --- | --- | --- |
| `LoRA` (low-rank adaptation) | a small correction learned beside frozen weights | yes, small | adapter is tiny | narrow data, narrow skill |
| `QLoRA` (quantized LoRA) | LoRA over a base stored in 4 bits | yes, small | adapter is tiny | the same |
| `merge` | weights of several fine-tunes combined | no | same | unpredictable behaviour |
| `distill` | a student learns to imitate a teacher | yes | the student's | copies the teacher's mistakes |
| `pruned` | weights or whole parts removed | usually | smaller if structured | lost accuracy |
| `abliterated` | the tendency to refuse is removed | no | same | behaves differently, unsafe requests accepted |
| `heretic` | abliteration with an automatic search | no, only trials | same | trusts its two scores |
| `uncensored` | an informal word for several methods | depends | depends | read the model card |

### LoRA and merge

**LoRA** does not change the model's weights $W$. It trains two much smaller matrices, $B$ and $A$, and adds their product to $W$. These added weights are called the **adapter**. Their width $r$ is the **rank**: a larger $r$ can express a bigger change. The adapter has $2dr$ weights against $d^2$ in $W$, a ratio of $2r/d$: 1.6% for $d=2048$, $r=16$.

$\Delta W$ is the change the weights need. Each number is a push on one word after one sentence. The figure tries two lessons on a tiny 4 by 4 matrix:

![LoRA at rank 1 learns a polite manner completely but only one of four capitals](/assets/img/graphics/post_20/gray/lora_steps_dark.webp){: .dark }
![LoRA at rank 1 learns a polite manner completely but only one of four capitals](/assets/img/graphics/post_20/gray/lora_steps_light.webp){: .light }

"Be polite" is **one rule**: the same words go up and down whatever the request, so rank 1 is exact with half the numbers. The capitals are **four separate facts**: rank 1 keeps France → Paris and learns nothing about the others, and the rank that learns all four trains twice as many numbers as the matrix holds. You do not know beforehand how your lesson splits, so compare the trained model on your task. The curve below shows the trade-off between the two:

![Change missed and adapter size as the LoRA rank grows](/assets/img/graphics/post_20/gray/lora_dark.webp){: .dark }
![Change missed and adapter size as the LoRA rank grows](/assets/img/graphics/post_20/gray/lora_light.webp){: .light }

The curve assumes that a small rank can express most of the change. This is more likely for a change of tone or format than for a lot of new knowledge. After training, $BA$ can be added into $W$, so the model is as fast as before.

**QLoRA** is LoRA on a model stored in 4 bits. It is explained in section 5.

**Merge** averages the weights of two models with the same architecture, usually two fine-tunes of one base:

![Error on each model's task as the mixing share changes](/assets/img/graphics/post_20/gray/merge_dark.webp){: .dark }
![Error on each model's task as the mixing share changes](/assets/img/graphics/post_20/gray/merge_light.webp){: .light }

A merged model is not trained again, so test it on both tasks.

### Abliteration

Models are often trained to refuse some requests. **Abliteration** removes that habit without training. [Arditi et al.](https://arxiv.org/abs/2406.11717) found that in the chat models they studied, refusing is mostly linked to **one direction** in the model's internal vectors $h$. Call that direction $r$, with length 1. Abliteration removes it from every $h$:

<details markdown="1">
<summary>Formula</summary>

$$
h'=(I-rr^\top)\,h,\qquad\lVert r\rVert=1
$$

Here $I$ is the identity matrix, so $rr^\top h$, the part of $h$ along $r$, is simply subtracted.

</details>

![Abliteration projects hidden vectors along the refusal direction, more or less strongly](/assets/img/graphics/post_20/gray/abl_dark.webp){: .dark }
![Abliteration projects hidden vectors along the refusal direction, more or less strongly](/assets/img/graphics/post_20/gray/abl_light.webp){: .light }

The edited model also behaves differently elsewhere. Do not give it access to user accounts.

### Distillation

Distillation trains a small model, the **student**, to copy a large one, the **teacher**. The student learns the teacher's probability for every possible next token, not only the best one.

<details markdown="1">
<summary>Formula</summary>

The model gives each token a score $z_i$. A **temperature** $T$ above 1 makes the probabilities more even, so the small ones also count in the loss:

$$
p_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad \mathcal L=T^2\,\mathrm{KL}\!\left(p^{(T)}_{\text{teacher}}\,\middle\|\,p^{(T)}_{\text{student}}\right)
$$

</details>

![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_dark.webp){: .dark }
![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_light.webp){: .light }

That is the [classic method](https://arxiv.org/abs/1503.02531). For language models, distillation often means something simpler: train the student on text written by the teacher. DeepSeek did this for its R1-Distill models, Qwen and Llama models [trained on 800,000 examples](https://huggingface.co/deepseek-ai/DeepSeek-R1) from DeepSeek-R1.

### Pruning

Pruning removes weights to make a model cheaper. The simplest method is [by size](https://arxiv.org/abs/1506.02626): set the weights close to zero to zero, then train again to recover the lost accuracy.

<details markdown="1">
<summary>Formula</summary>

$$
W'=M\odot W,\qquad M_{ij}=\mathbb 1\!\left[\,|W_{ij}|>\tau\,\right]
$$

$\tau$ is the limit below which a weight is removed.

</details>

![Magnitude pruning at three thresholds, with the error before and after retraining](/assets/img/graphics/post_20/gray/prune_dark.webp){: .dark }
![Magnitude pruning at three thresholds, with the error before and after retraining](/assets/img/graphics/post_20/gray/prune_light.webp){: .light }

![Test error against the share of weights removed, with and without retraining](/assets/img/graphics/post_20/gray/prune_err_dark.webp){: .dark }
![Test error against the share of weights removed, with and without retraining](/assets/img/graphics/post_20/gray/prune_err_light.webp){: .light }

What your choice of cut means:

- **Up to about 60%:** little is lost. You save memory only if your software can skip the zeros.
- **60 to 80%:** train again after pruning, and test rare cases.
- **Beyond 80%:** a smaller model is usually a better choice.

These limits come from a toy model. On real models, [SparseGPT](https://arxiv.org/abs/2301.00774) pruned GPT-family models to 50% without retraining at minimal loss of accuracy, and reached 60% on the 175 billion weight OPT and BLOOM models. **Structured** pruning removes whole parts of the network instead of single weights, so the model becomes [smaller](https://arxiv.org/abs/2310.06694).

### Heretic

[Heretic](https://github.com/p-e-w/heretic) is a tool that does abliteration automatically. It tries many settings $\theta$: which layers to change and how strongly. It looks for settings that give few refusals and keep the model close to the original:

<details markdown="1">
<summary>Formula</summary>

$$
\min_\theta\ \Big(\text{refusals}(\theta),\ \ \mathrm{KL}\big(p_{\text{original}}\,\|\,p_\theta\big)\Big)
$$

</details>

The distance to the original (KL) is measured on harmless requests only.

![Refusals against drift as the ablation strength changes](/assets/img/graphics/post_20/gray/heretic_dark.webp){: .dark }
![Refusals against drift as the ablation strength changes](/assets/img/graphics/post_20/gray/heretic_light.webp){: .light }

What your choice of $\alpha$ means:

- **Too weak:** the model still refuses.
- **Working range:** a small change in $\alpha$ changes a lot. Test on your own tasks.
- **Too strong:** there are no refusals left to remove, and the model moves further from the original.

### Uncensored

`uncensored` says the model refuses less. It does not say how this was done. One [known method](https://erichartford.com/uncensored-models) removes the refusals from the training examples $\mathcal D$ and trains the base model on the rest:

<details markdown="1">
<summary>Formula</summary>

$$
\mathcal D'=\{(x,y)\in\mathcal D : y \text{ is not a refusal}\}
$$

</details>

![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_dark.webp){: .dark }
![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_light.webp){: .light }

A password assistant gets mostly harmless requests, so you gain little. But the model may now accept a request to open someone else's account.

---

## 5. Quantization and File Format: `Q4_K_M.gguf`

`gguf` is the file format of [llama.cpp](https://github.com/ggml-org/llama.cpp), a program that runs models. `Q4_K_M` is one of its ways to store each weight in about 4 to 5 bits instead of 16. This is called **quantization**.

### Number types, quantization methods, file formats and runtimes

| Kind            | Name                                 | What it is                                                                       |
| --------------- | ------------------------------------ | -------------------------------------------------------------------------------- |
| **Number type** | `FP32`, `FP16`                       | floating point (FP) on 32 or 16 bits                                             |
|                 | `BF16`                               | *brain floating point*: 16 bits, the range of FP32 with less fineness            |
|                 | `INT8`, `INT4`                       | integers: 256 or 16 marks, plus a scale                                          |
| **Bit widths**  | `W4A16`                              | 4 bits for the weights, 16 for the activations                                   |
| **Method**      | `GPTQ`                               | a post-training quantization for GPT (generative pre-trained transformer) models |
|                 | `AWQ`                                | activation-aware weight quantization                                             |
|                 | `QAT`                                | quantization-aware training: trained knowing it would be rounded                 |
|                 | `imatrix`, `UD`                      | measurements or per-layer choices that guide where precision goes                |
| **File format** | `gguf`, `safetensors`, `ONNX`        | how a model is written to disk (`ONNX` also stores the computation graph)        |
| **Runtime**     | llama.cpp, `MLX`, ExLlamaV3 (`EXL3`) | the program that runs them, sometimes with its own format                        |

### How a number is quantized

To quantize, divide by a scale, round to a whole number and store that number. To use it, multiply by the scale again. 

The figure follows four weights through every step, and then the same four with one very large weight among them:

![Four weights quantized to 4-bit whole numbers and rebuilt, without and with an outlier: scale, rounding, stored bits and error](/assets/img/graphics/post_20/gray/quant_steps_dark.webp){: .dark }
![Four weights quantized to 4-bit whole numbers and rebuilt, without and with an outlier: scale, rounding, stored bits and error](/assets/img/graphics/post_20/gray/quant_steps_light.webp){: .light }

The model stores the whole numbers, and one scale for each small group of weights. The allowed values do not have to be evenly spaced. Most weights are close to zero, so **NF4** (4-bit NormalFloat) puts more of its 16 values there:

![Sixteen evenly spaced levels against the NF4 levels on bell-shaped weights](/assets/img/graphics/post_20/gray/nf4_dark.webp){: .dark }
![Sixteen evenly spaced levels against the NF4 levels on bell-shaped weights](/assets/img/graphics/post_20/gray/nf4_light.webp){: .light }

### What can be quantized

| What | When it exists | Effect of fewer bits |
| --- | --- | --- |
| **Weights** | always | smaller file, less memory |
| **KV cache** | grows with the conversation | longer context on the same card |
| **Activations**, the numbers computed from your input | while a token is computed | faster computation, but example inputs are needed to choose the scales |
| **The scales** | one per block of weights | a few tenths of a bit saved per weight, called *double quantization* |

![Memory for weights and KV cache of a 30B model at 16, 8 and 4 bits](/assets/img/graphics/post_20/gray/qmem_dark.webp){: .dark }
![Memory for weights and KV cache of a 30B model at 16, 8 and 4 bits](/assets/img/graphics/post_20/gray/qmem_light.webp){: .light }

These numbers assume every weight uses that many bits. Real files are larger, because some parts keep more bits.

### QLoRA: training on a quantized base

[QLoRA](https://arxiv.org/abs/2305.14314) stores the model's weights in NF4 and trains only the adapter:

<details markdown="1">
<summary>Formula</summary>

$$
y=\big(\underbrace{\mathrm{dequantize}(W_{\mathrm{NF4}})}_{\text{frozen, rebuilt in 16 bits to compute}}+\underbrace{BA}_{\text{trained, 16 bits}}\big)\,x
$$

</details>

The 4 bits are only for **storage**. Before a computation, the weights are turned back into 16-bit numbers. Training changes only $A$ and $B$. Weights take $M=N\,b/8$ bytes at $b$ bits, so 16 bits to 4 bits divides the memory by 4: 57 GiB to 14 GiB here.

### How outliers affect quantization

If two allowed values are $\Delta$ apart, rounding changes a weight by at most $\Delta/2$. One very large weight, an **outlier**, forces a larger $\Delta$ on all the others. In the figure above, one weight of 4.00 raises the step from 0.067 to 0.571, and two of the other three weights become zero.

A quantized model can still write well and get worse at arithmetic, code or less common languages. Test it on your task.

### Memory needed: weights and KV cache

![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_dark.webp){: .dark }
![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_light.webp){: .light }

These are [published file sizes](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF). `Q4_K_M` weighs 17.3 GiB. The model also needs the **key/value (KV) cache**. For each token already read, every layer keeps two short lists of numbers, the key and the value, so that attention does not recompute them. Each list is split into 4 parts, called heads, of 128 numbers.

For our model the cache takes 0.75 GiB for 8,192 tokens and 24 GiB for the maximum of 262,144. A 24 GiB card keeps about 6.7 GiB after the weights, room for about 73,000 tokens.

<details markdown="1">
<summary>Formula</summary>

With $L$ layers, $h$ heads of size $d_h$ and $B$ bytes per number, $T$ tokens need:

$$
M_{\text{KV}}(T)=2\,L\,h\,d_h\,B\,T
$$

Here $L=48$, $h=4$, $d_h=128$ and $B=2$.

</details>

### Speculative decoding

`draft` or `EAGLE` (Extrapolation Algorithm for Greater Language-model Efficiency) refer to **speculative decoding**, which `MTP` (multi-token prediction) can also do. A small model guesses several tokens, and the large model checks them all at once. It makes the model faster.

---

## Summary of the Name

| Piece         | Meaning                           | Ask yourself                         |
| ------------- | --------------------------------- | ------------------------------------ |
| `Qwen3`       | family, licence                   | may I use it this way?               |
| `30B-A3B`     | 30 billion, 3 active              | does the whole thing fit?            |
| `Instruct`    | follows requests                  | is the chat template right?          |
| `2507`        | July 2025                         | is it the version I tested?          |
| `abliterated` | says it was edited to refuse less | should this have access to accounts? |
| `Q4_K_M.gguf` | about 4 to 5 bits, for llama.cpp  | does it still pass my task?          |

For our password assistant, take the `Instruct` model, not an abliterated one, in the smallest file that passes your tests. Your code must check permissions: the model's name does not protect the accounts.

---

## Model Family Tree

The tree shows which models come from which.

A model can come from another in three ways. It is trained further from the same weights. Or it uses the same design and is trained from zero. Or it is distilled from it.

![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_dark.webp){: .dark }
![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_light.webp){: .light }

Click to enlarge. Names and dates come mostly from Wikipedia's [list of large language models](https://en.wikipedia.org/wiki/List_of_large_language_models). It is not complete. An arrow means a [paper](https://arxiv.org/abs/2501.12948), model card or release note states the link (Wikipedia for ChatGPT). The dashed arrows from the Transformer come from general knowledge. A faint line only shows time: it does not mean one model comes from another.

- **2017, [Transformer](https://arxiv.org/abs/1706.03762).** A design built on attention. Most models below use it.
- **2018, GPT and [BERT](https://arxiv.org/abs/1810.04805).** GPT (generative pre-trained transformer) predicts the next word. BERT (Bidirectional Encoder Representations from Transformers) fills in hidden words, reading both sides.
- **2019 to 2021, BERT's descendants.** [RoBERTa](https://arxiv.org/abs/1907.11692) trains it better, [DistilBERT](https://arxiv.org/abs/1910.01108) shrinks it, [DeBERTa](https://arxiv.org/abs/2006.03654) changes how attention treats position, and [DeBERTaV3](https://arxiv.org/abs/2111.09543), with the multilingual **mDeBERTaV3**, changes pretraining.
- **2020, [GPT-3](https://arxiv.org/abs/2005.14165).** A very large model that can follow examples written in the prompt, the text you give it.
- **2022, [InstructGPT](https://arxiv.org/abs/2203.02155) and ChatGPT.** Training on human preferences makes the model follow requests.
- **2023, open weights.** Many people get LLaMA, and [Alpaca](https://github.com/tatsu-lab/stanford_alpaca) is trained further from it.
- **2023, more families.** Claude, [Gemini](https://arxiv.org/abs/2312.11805), Grok, Qwen and [Mistral 7B](https://arxiv.org/abs/2310.06825) arrive. [Mixtral](https://arxiv.org/abs/2401.04088) keeps Mistral 7B's architecture and adds 8 experts per block, 2 used per token. DeepSeek's first model [largely follows LLaMA's design](https://arxiv.org/abs/2401.02954).
- **2024, new parts and reasoning.** [Gemma](https://arxiv.org/abs/2403.08295) builds on Gemini's research. [DeepSeek-V2](https://arxiv.org/abs/2405.04434) brings its own attention, multi-head latent attention (MLA), and its own experts. [Mistral NeMo](https://mistral.ai/news/mistral-nemo/), built with NVIDIA, later carries [Pixtral](https://arxiv.org/abs/2410.07073), which adds vision. [Codestral Mamba](https://mistral.ai/news/codestral-mamba/) is not a Transformer. OpenAI's o1 thinks before answering.
- **2025, [DeepSeek-R1](https://arxiv.org/abs/2501.12948)** publishes a method for reasoning, reinforcement learning with checks, and its weights. The smaller R1-Distill models are Qwen and Llama models taught to imitate it, so one name has two parents. [Magistral](https://arxiv.org/abs/2506.10910) and [Devstral](https://arxiv.org/abs/2509.25193) start from Mistral's Small and Medium models, and [gpt-oss](https://arxiv.org/abs/2508.10925) brings OpenAI back to open weights.

---

## 6. AI Agents

The word **agent** means someone who acts for someone else.

In AI, an agent is a model that runs in a loop:

1. **Read** the situation: the request, and what happened so far.
2. **Choose** an action: answer, or call a tool such as `send_reset_link(email)`.
3. **Run** it, outside the model.
4. **Look** at the result, and start again until the task is done.

A **tool** is a function in your code. The model cannot run it. It writes which function to call and with which values, and your code runs it.

### Workflows and agents

Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) separates two designs:

| Design | Who decides the next step | Good for | Password example |
| --- | --- | --- | --- |
| **Workflow** | your code, on a fixed path | known steps, predictable cost | check the email, send the link, confirm |
| **Agent** | the model, as it goes | open problems | *"I cannot log in and I do not know why"* |

Start with the simplest design that works.

### Types of agents

The loop is the same. What changes is how the situation comes in and how the action goes out.

| Agent                     | Reads                      | Acts by                         | The hard part                                               |
| ------------------------- | -------------------------- | ------------------------------- | ----------------------------------------------------------- |
| **Text**                  | messages, files            | replies and tool calls          | staying on task over many steps                             |
| **Voice**                 | your speech                | speaking, and tool calls        | answering fast enough, and being interrupted                |
| **Visual** (computer use) | screenshots                | mouse clicks and keystrokes     | finding the right button, and recovering from a wrong click |
| **Coding**                | a repository, test results | editing files, running commands | knowing when it is really done                              |

The kinds overlap: a coding agent can also take voice and click in a window.

### Voice agents

In a conversation, people answer after about [200 milliseconds](https://www.pnas.org/doi/10.1073/pnas.0903616106). A voice agent is compared with that.

- **Cascade:** speech-to-text (STT) writes down what you said, an LLM answers in text, and text-to-speech (TTS) reads it out. A voice activity detector (VAD) guesses when you stopped talking.
- **Speech-to-speech:** one model takes audio in and gives audio out.

In a cascade the delays add up: for example 300 ms, 500 ms and 200 ms make one second. So each step starts before the previous one has finished, which is called **streaming**. Speech-to-speech can be faster and keeps the tone of voice. A cascade is easier to debug. [Deepgram](https://deepgram.com/learn/speech-to-speech-vs-cascade-voice-agent-architecture), which sells speech models, says the cascade is the usual choice in production.

### Visual agents

A visual agent looks at a screenshot and says where to click. It uses a **vision-language model (VLM)**, which reads images and text. It is useful when a program has no other way in than its window, but a moved button or a popup can stop it. [OSWorld](https://arxiv.org/abs/2404.07972) is a standard test for these agents.

### Coding agents

A coding agent edits a file, runs the tests, reads the error and tries again. The test result does not train the model. Check what the agent changed: if it can edit the tests, it can make them pass without fixing the code.

---

## 7. Models Used in Agents

You will see lists of "types of LLMs for agents". They mix size, type of input and method, and they are not a standard.

| Short name | Stands for | What it is |
| --- | --- | --- |
| **SLM** | small language model | few enough parameters to run cheaply, sometimes on a laptop or phone |
| **LLM** | large language model | the general purpose one |
| **VLM** | vision-language model | reads images and text |
| **LRM** | large reasoning model | writes reasoning before answering |
| **LAM** | large action model | tuned to call tools. Often a marketing name |
| **HRM** | [hierarchical reasoning model](https://arxiv.org/abs/2506.21734) | a slow planning module above a fast working one. Research |
| **LCM** | [large concept model](https://arxiv.org/abs/2412.08821) | predicts the next **sentence**, as a vector, instead of the next token. Research from Meta |
| **LCM** | [latent consistency model](https://arxiv.org/abs/2310.04378) | generates **images** in very few steps. A different thing with the same letters |

So LCM can mean two different things. Only the image one is a tool you can use today.

### Small language models

An agent calls a model many times, often for simple jobs: sort the request, choose a tool, find an email address. A [paper](https://arxiv.org/abs/2506.02153) from NVIDIA argues that small models are enough for most of these. LinkedIn says it [trains small models by distillation](https://venturebeat.com/infrastructure/why-linkedin-says-prompting-was-a-non-starter-and-small-models-was-the) from a large one.

### Evaluating a small model

Test on real requests that you kept aside. Compare the small model, the large model, and a system that sends each request to one of them. Measure: was the task done, were the tools called correctly, was anything done without permission, how slow are the slowest 5% of answers, and what does one successful task cost, retries included.

### Example design: a password assistant

```mermaid
flowchart LR
    U["User: I cannot log in"] --> R["SLM: what kind of problem?"]
    R -->|"known: forgot password"| W["Workflow: send reset link"]
    R -->|"unclear"| L["LLM agent: ask, check, decide"]
    L --> H["Human, if unsure or risky"]
```

Common cases follow fixed code, which is cheap. The other cases go to the large model.

### Checks before building an agent

- **What is the baseline?** Would a form and two rules solve it?
- **How do errors add up?** If each step works 95% of the time and the steps are independent, ten steps in a row work $0.95^{10}\approx 60\%$ of the time.
- **What can it break?** Reading an account and changing it are not the same permission.
- **How will you know?** Keep real conversations as a test set, and read the failures.

**Next:** part 2 explains how training changes what a model says. Part 3 covers the code around an agent, and part 4 the loop itself.

---

## References

- [Qwen3 technical report](https://arxiv.org/abs/2505.09388)
- [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic
- [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153), a position paper
- [Universals in turn-taking in conversation](https://www.pnas.org/doi/10.1073/pnas.0903616106)
- [Switch Transformer](https://arxiv.org/abs/2101.03961) and [Mixtral](https://arxiv.org/abs/2401.04088), on mixtures of experts
- [Refusal is mediated by a single direction](https://arxiv.org/abs/2406.11717)
- [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [distillation](https://arxiv.org/abs/1503.02531)
- [LLM.int8()](https://arxiv.org/abs/2208.07339), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978)
- [Speculative decoding](https://arxiv.org/abs/2211.17192) and [EAGLE](https://arxiv.org/abs/2401.15077)
