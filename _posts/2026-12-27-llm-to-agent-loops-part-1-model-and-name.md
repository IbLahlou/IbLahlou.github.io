---
title: "From LLM to AI Agent Loops, Part 1: Reading a Model's Name"
description: "Read a model name piece by piece, then meet the agents built on it: voice, visual, and the small models inside."
date: 2026-12-27 12:00:00 +0000
categories:
  - Machine Learning
  - Natural Language Processing
tags:
  - llm
  - mixture-of-experts
  - post-training
  - quantization
math: true
pin: true
mermaid: true
image:
  path: /assets/img/panels/panel20@4x.webp
---
# Introduction

`Qwen3-30B-A3B-Instruct-2507-abliterated-Q4_K_M.gguf`

Its name claims to say who made the model, how big it is, how it was trained, what was changed afterwards and how its numbers are stored. Suffixes are conventions, not proof, so check the model cards.

In 2018 `bert-base-uncased` needed little more. Then training split into stages and `Instruct` appeared, while `7B` or `70B` decided whether you could run a model at all. Since 2023, with open weights, people who trained none of these models tune, merge, edit and compress them. A name now records what was **done** to a model, by several hands.

The [last post]({% post_url 2026-12-26-text-embeddings-and-retrieval-foundations %}) ended with a machine that finds the answer to *"How do I reset my password?"*. Before you ask a model to **do** it, read what you are trusting. We decode the name left to right, then give the model something to act with.

---

## 1. Family and Licence: `Qwen3`

`Qwen3` is a family of large language models (LLMs): it tells you the maker and, through the licence, your rights. Licence and access are separate questions, since an openly licensed model can also be sold as a service.

| Kind | You get | Example |
| --- | --- | --- |
| [Open source AI](https://opensource.org/ai/open-source-ai-definition) | the right to use, study, modify and share it, with what is needed to modify it: weights, code and information about the data | few models |
| Open weights | the weights, under a standard or a custom licence | Qwen3 and `gpt-oss` (Apache 2.0), Llama 3.3 (custom) |
| Commercial API (application programming interface) | answers, not weights | hosted models |

**Weights**, the numbers learned in training, let you run and modify a model, not necessarily rebuild it. An API needs no hardware, but your data leaves your machines and the model can change under you.

---

## 2. Size and Mixture of Experts: `30B-A3B`

About **30 billion** parameters in total, about **3 billion** active for each token. That difference is a **mixture of experts (MoE)**.

A **token**, from the Old English *tācn*, a sign or symbol, is a unit the tokenizer encodes: often a piece of a word, punctuation or a space. In a dense Transformer, every token goes through the same feed-forward weights. Here each such block is split into 128 small experts, and a **router**, a small linear layer, scores them and picks 8 for the current token:

![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_dark.webp){: .dark }
![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_light.webp){: .light }

For a token's vector $x$:

$$
s=W_g\,x,\qquad S=\mathrm{top}_8(s),\qquad y=\sum_{i\in S}\frac{e^{s_i}}{\sum_{j\in S}e^{s_j}}\,E_i(x)
$$

This is where both numbers of the name come from. About 29 of the 30.5 billion parameters sit in the experts. A token uses 8 of 128, so about 1.8 billion of them, plus the 1.5 billion every token uses: about 3 billion.

The point to remember: MoE saves **computation**, not **memory**. The next token may need any expert, so all 30.5 billion numbers must be within reach. Parts can be kept in ordinary memory instead of the graphics processing unit (GPU), at the price of speed.

> **Combining for performance.** Quantization makes the experts fit, and MoE keeps each token cheap, so the two work well together. The router is tiny, $2048\times128$ numbers per layer, so keeping it at higher precision costs almost nothing. A LoRA on every expert is multiplied by 128: adapting the attention layers is the cheaper first try.
{: .prompt-tip }

Other size words: `8x7B` is 8 experts on a 7B design, under 56B in total because parts are shared. `128K` or `1M` is the context length. `Mini`, `Pro`, `Flash` or `Turbo` are vendor labels: compare numbers.

---

## 3. Training Stages: `Base`, `Instruct`, `Thinking`

A model is often made in stages, and the name often says which was the last. Each changes its **policy**: the probability it gives to each possible next token.

1. **Pretraining.** Predict the next token of a huge pile of text. The result, `Base`, continues documents rather than answering.
2. **Supervised fine-tuning (SFT).** It learns from example conversations to follow requests.
3. **Preference training.** Judges say which of two answers is better. Reinforcement Learning from Human Feedback (**RLHF**) turns the votes into a score; Direct Preference Optimization (**DPO**) learns from the pairs directly.
4. **Reinforcement learning with verifiable rewards (RLVR).** A program checks the result, such as a passing test, and what works is reinforced.

![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_dark.webp){: .dark }
![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_light.webp){: .light }

Invented numbers for one stage: outlines before, filled bars after. Why the bars move is **part 2**.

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

`2507` is a release stamp, July 2025, and `v0.1` a version number. `Preview` and `Exp` warn that it may be replaced or withdrawn.

---

## 4. Model Edits: `LoRA`, `merge`, `distill`, `abliterated`

The graphs in this section are computed on toy data.

Third parties usually add these after release. An edited model is a **different model**, with a different author to trust.

| In the name | What was done | Training? | File size | Main risk |
| --- | --- | --- | --- | --- |
| `LoRA` (low-rank adaptation) | a small correction learned beside frozen weights | yes, small | adapter is tiny | narrow data, narrow skill |
| `QLoRA` (quantized LoRA) | LoRA over a base stored in 4 bits | yes, small | adapter is tiny | the same |
| `merge` | weights of several fine-tunes combined | no | same | unpredictable behaviour |
| `distill` | a student learns to imitate a teacher | yes | the student's | copies the teacher's mistakes |
| `pruned` | weights or whole parts removed | usually | smaller if structured | lost accuracy |
| `abliterated` | refusal direction projected out | no | same | drift, safety removed |
| `heretic` | abliteration with an automatic search | no, only trials | same | trusts its two scores |
| `uncensored` | an informal word for several methods | depends | depends | read the model card |

### LoRA and merge

**LoRA** keeps a weight matrix $W$ frozen and trains only two thin matrices beside it. Their product can express a change of rank $r$ at most, with $2dr$ numbers in place of $d^2$: for $d=2048$ and $r=16$, 1.6%.

![Change missed and adapter size as the LoRA rank grows](/assets/img/graphics/post_20/gray/lora_dark.webp){: .dark }
![Change missed and adapter size as the LoRA rank grows](/assets/img/graphics/post_20/gray/lora_light.webp){: .light }

The curve assumes the change you need lies in a few directions, likelier for tone or format than for new knowledge. Afterwards $BA$ can be added into $W$, at no cost in speed.

**QLoRA** does this over a quantized base: see section 5.

**Merge** averages the weights of two models with the same architecture, usually two fine-tunes of one base:

![Error on each model's task as the mixing share changes](/assets/img/graphics/post_20/gray/merge_dark.webp){: .dark }
![Error on each model's task as the mixing share changes](/assets/img/graphics/post_20/gray/merge_light.webp){: .light }

A merge has no training step to repair it, so test both tasks.

### Abliteration

The word blends *ablation*, cutting a part out, with *obliterate*. **Abliterated** means someone tried to remove the model's habit of refusing. In the chat models studied by [Arditi et al.](https://arxiv.org/abs/2406.11717), refusal is carried largely by **one direction** $r$ inside the hidden vectors $h$. Take $r$ with length 1. It can be projected out of $h$:

$$
h'=(I-rr^\top)\,h,\qquad\lVert r\rVert=1
$$

Here $I$ is the identity matrix, so $rr^\top h$, the part of $h$ along $r$, is simply subtracted.

![Abliteration projects hidden vectors along the refusal direction, more or less strongly](/assets/img/graphics/post_20/gray/abl_dark.webp){: .dark }
![Abliteration projects hidden vectors along the refusal direction, more or less strongly](/assets/img/graphics/post_20/gray/abl_light.webp){: .light }

The edit is not free, and for an assistant that can act on accounts it is the wrong download.

### Distillation

A large **teacher** gives a whole distribution over next tokens, and a smaller **student** learns to match it: *Reset* is almost as good as *Forgot*, *banana* is not.

With scores $z_i$ and a **temperature** $T$:

$$
p_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad \mathcal L=T^2\,\mathrm{KL}\!\left(p^{(T)}_{\text{teacher}}\,\middle\|\,p^{(T)}_{\text{student}}\right)
$$

![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_dark.webp){: .dark }
![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_light.webp){: .light }

For language models the word often means something simpler than this [classic method](https://arxiv.org/abs/1503.02531): fine-tune the student on the teacher's text. The R1-Distill models are Qwen and Llama models [fine-tuned on 800,000 samples](https://huggingface.co/deepseek-ai/DeepSeek-R1) curated with DeepSeek-R1.

### Pruning

The oldest recipe is [by magnitude](https://arxiv.org/abs/1506.02626): weights close to zero are set to zero, then the model is trained again to recover.

$$
W'=M\odot W,\qquad M_{ij}=\mathbb 1\!\left[\,|W_{ij}|>\tau\,\right]
$$

![Magnitude pruning at three thresholds, with the error before and after retraining](/assets/img/graphics/post_20/gray/prune_dark.webp){: .dark }
![Magnitude pruning at three thresholds, with the error before and after retraining](/assets/img/graphics/post_20/gray/prune_light.webp){: .light }

![Test error against the share of weights removed, with and without retraining](/assets/img/graphics/post_20/gray/prune_err_dark.webp){: .dark }
![Test error against the share of weights removed, with and without retraining](/assets/img/graphics/post_20/gray/prune_err_light.webp){: .light }

What your choice of cut means:

- **Up to about 60%:** take it if your runtime can skip zeros. Without that, you gain nothing in memory.
- **60 to 80%:** plan a retraining run, and data for it. Check rare cases, which often degrade before the average does.
- **Beyond 80%:** a smaller model trained or distilled for the job is usually the better choice.

These borders belong to the toy. **Structured** pruning removes whole layers, attention heads or dimensions, giving a truly [smaller model](https://arxiv.org/abs/2310.06694).

### Heretic

[Heretic](https://github.com/p-e-w/heretic) is abliteration with the hand-tuning removed. How hard to push, and where, are parameters $\theta$, and an optimizer searches for them with two scores to lower at once:

$$
\min_\theta\ \Big(\text{refusals}(\theta),\ \ \mathrm{KL}\big(p_{\text{original}}\,\|\,p_\theta\big)\Big)
$$

The KL term is measured on harmless requests, so it says nothing about the rest.

![Refusals against drift as the ablation strength changes](/assets/img/graphics/post_20/gray/heretic_dark.webp){: .dark }
![Refusals against drift as the ablation strength changes](/assets/img/graphics/post_20/gray/heretic_light.webp){: .light }

What your choice of $\alpha$ means:

- **Too weak:** you have changed the model and it still refuses.
- **Working range:** small steps matter. Compare settings on your own tasks, not only on refusals.
- **Too strong:** no refusal is left to remove, so every further step only moves the model away from the original.

### Uncensored

A claim about the result, not a method. One [well known recipe](https://erichartford.com/uncensored-models) filters the refusals out of an instruction dataset $\mathcal D$ and fine-tunes the base model on the rest:

$$
\mathcal D'=\{(x,y)\in\mathcal D : y \text{ is not a refusal}\}
$$

![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_dark.webp){: .dark }
![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_light.webp){: .light }

For a password assistant, requests are mostly harmless, so you gain little, while a request to open someone else's account is where the answer can flip. Only the model card says how an `uncensored` model was made.

---

## 5. Quantization and File Format: `Q4_K_M.gguf`

`gguf` is the file format of [llama.cpp](https://github.com/ggml-org/llama.cpp), and `Q4_K_M` one of its recipes, about 4 to 5 bits per weight instead of 16. This is **quantization**: each value gets one of a fixed number of amounts.

### Number types, quantization methods, file formats and runtimes

| Kind | Name | What it is |
| --- | --- | --- |
| **Number type** | `FP32`, `FP16` | floating point (FP) on 32 or 16 bits |
| | `BF16` | *brain floating point*: 16 bits, the range of FP32 with less fineness |
| | `INT8`, `INT4` | integers: 256 or 16 marks, plus a scale |
| **Bit widths** | `W4A16` | 4 bits for the weights, 16 for the activations |
| **Method** | `GPTQ` | a post-training quantization for GPT (generative pre-trained transformer) models |
| | `AWQ` | activation-aware weight quantization |
| | `QAT` | quantization-aware training: trained knowing it would be rounded |
| | `imatrix`, `UD` | measurements or per-layer choices that guide where precision goes |
| **File format** | `gguf`, `safetensors`, `ONNX` | how a model is written to disk (`ONNX` also stores the computation graph) |
| **Runtime** | llama.cpp, `MLX`, ExLlamaV3 (`EXL3`) | the program that runs them, sometimes with its own format |

### How a number is quantized

No trick: divide by a scale, round, keep the integer. Four weights, 4-bit integers from $-7$ to $7$:

$$
s=\frac{0.47}{7}=0.0671,\qquad
[\,0.31,\,-0.12,\,0.05,\,-0.47\,]
\;\xrightarrow{\ \mathrm{round}(w/s)\ }\;
[\,5,\,-2,\,1,\,-7\,]
\;\xrightarrow{\ \times s\ }\;
[\,0.336,\,-0.134,\,0.067,\,-0.470\,]
$$

Stored: the integers and one scale per block. Levels need not be even. Weights crowd around zero, so **NF4** (4-bit NormalFloat) puts more levels there:

![Sixteen evenly spaced levels against the NF4 levels on bell-shaped weights](/assets/img/graphics/post_20/gray/nf4_dark.webp){: .dark }
![Sixteen evenly spaced levels against the NF4 levels on bell-shaped weights](/assets/img/graphics/post_20/gray/nf4_light.webp){: .light }

### What can be quantized

| What | When it exists | Effect of fewer bits |
| --- | --- | --- |
| **Weights** | always | smaller file, less memory |
| **KV cache** | grows with the conversation | longer context on the same card |
| **Activations** | while a token is computed | less bandwidth and faster kernels, needs calibration data to choose the scales |
| **The scales** | one per block of weights | a few tenths of a bit saved per weight, called *double quantization* |

![Memory for weights and KV cache of a 30B model at 16, 8 and 4 bits](/assets/img/graphics/post_20/gray/qmem_dark.webp){: .dark }
![Memory for weights and KV cache of a 30B model at 16, 8 and 4 bits](/assets/img/graphics/post_20/gray/qmem_light.webp){: .light }

These are pure bit counts. Real files are larger, because some layers keep more bits.

### QLoRA: training on a quantized base

[QLoRA](https://arxiv.org/abs/2305.14314) stores the frozen base in NF4 and trains only the adapter:

$$
y=\big(\underbrace{\mathrm{dequantize}(W_{\mathrm{NF4}})}_{\text{frozen, rebuilt in 16 bits to compute}}+\underbrace{BA}_{\text{trained, 16 bits}}\big)\,x
$$

The 4 bits are for **storage**: each block returns to 16 bits to be multiplied, and only $A$ and $B$ learn. The base of a 30B model then needs about 14 GiB instead of 57.

### How outliers affect quantization

With marks spaced by $\Delta$, a value inside the range is off by at most $\Delta/2$. One **outlier** stretches the ruler for everyone:

![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_dark.webp){: .dark }
![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_light.webp){: .light }

A quantized model can stay fluent and still lose on arithmetic, code or a rarer language. Test **your** task.

### Memory needed: weights and KV cache

![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_dark.webp){: .dark }
![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_light.webp){: .light }

These are [published file sizes](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF). `Q4_K_M` weighs 17.3 GiB. On top of it comes the **key/value (KV) cache**, what the model keeps about earlier tokens. For one conversation at 16 bits, with 48 layers, 4 key/value heads of size 128 and 2 bytes per number:

$$
2\times48\times4\times128\times2=98{,}304\ \text{bytes per token}
$$

That is 0.75 GiB for 8,192 tokens and 24 GiB for the full 262,144. A 24 GiB card has about 6.7 GiB left after the weights, room for roughly 73,000 tokens before the runtime's own buffers.

### Speculative decoding

`draft` or `EAGLE` (Extrapolation Algorithm for Greater Language-model Efficiency) point to **speculative decoding**, which `MTP` (multi-token prediction) can also serve: a small predictor proposes several tokens and the large model checks them in one pass.

---

## Summary of the Name

| Piece | Meaning | Ask yourself |
| --- | --- | --- |
| `Qwen3` | family, licence | may I use it this way? |
| `30B-A3B` | 30 billion, 3 active | does the whole thing fit? |
| `Instruct` | follows requests | is the chat template right? |
| `2507` | July 2025 | is it the version I tested? |
| `abliterated` | says it was edited to refuse less | should this have access to accounts? |
| `Q4_K_M.gguf` | about 4 to 5 bits, for llama.cpp | does it still pass my task? |

For our password assistant: the instruct model, not abliterated, in the smallest version that passes your tests. Permissions and checks in your code protect accounts, not the missing word.

---

## Model Family Tree

You can now read one name. The tree shows where many of them come from.

A model can **continue** another, by training further from its weights, **reuse its architecture** and learn again from scratch, or be **distilled** from it.

![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_dark.webp){: .dark }
![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_light.webp){: .light }

Click to enlarge. Names and dates come mostly from Wikipedia's [list of large language models](https://en.wikipedia.org/wiki/List_of_large_language_models), and it is a selection. Arrows are drawn where a [paper](https://arxiv.org/abs/2501.12948), model card, release note or, for ChatGPT, Wikipedia states the link; the dashed Transformer arrows rest on general knowledge. A maker's faint line is a timeline, **not** descent.

- **2017, [Transformer](https://arxiv.org/abs/1706.03762).** Attention replaces recurrence, and almost everything below builds on it.
- **2018, GPT and [BERT](https://arxiv.org/abs/1810.04805).** GPT (generative pre-trained transformer) predicts the next word. BERT (Bidirectional Encoder Representations from Transformers) fills in hidden words, reading both sides.
- **2019 to 2021, BERT's descendants.** [RoBERTa](https://arxiv.org/abs/1907.11692) trains it better, [DistilBERT](https://arxiv.org/abs/1910.01108) shrinks it, [DeBERTa](https://arxiv.org/abs/2006.03654) changes how attention treats position, and [DeBERTaV3](https://arxiv.org/abs/2111.09543), with the multilingual **mDeBERTaV3**, changes pretraining.
- **2020, [GPT-3](https://arxiv.org/abs/2005.14165).** At scale, a model follows examples written in the prompt.
- **2022, [InstructGPT](https://arxiv.org/abs/2203.02155) and ChatGPT.** Human preferences turn a text predictor into something you can ask.
- **2023, open weights.** LLaMA spreads and [Alpaca](https://github.com/tatsu-lab/stanford_alpaca) is fine-tuned from it. Names start to grow long.
- **2023, more families.** Claude, [Gemini](https://arxiv.org/abs/2312.11805), Grok, Qwen and [Mistral 7B](https://arxiv.org/abs/2310.06825) arrive. [Mixtral](https://arxiv.org/abs/2401.04088) keeps Mistral 7B's architecture and adds 8 experts per block, 2 used per token. DeepSeek's first model [largely follows LLaMA's design](https://arxiv.org/abs/2401.02954).
- **2024, new parts and reasoning.** [Gemma](https://arxiv.org/abs/2403.08295) builds on Gemini's research. [DeepSeek-V2](https://arxiv.org/abs/2405.04434) brings its own attention, multi-head latent attention (MLA), and its own experts. [Mistral NeMo](https://mistral.ai/news/mistral-nemo/), built with NVIDIA, later carries [Pixtral](https://arxiv.org/abs/2410.07073), which adds vision. [Codestral Mamba](https://mistral.ai/news/codestral-mamba/) is not a Transformer. OpenAI's o1 thinks before answering.
- **2025, [DeepSeek-R1](https://arxiv.org/abs/2501.12948)** publishes a method for reasoning, reinforcement learning with checks, and its weights. The smaller R1-Distill models are Qwen and Llama models taught to imitate it, so one name has two parents. [Magistral](https://arxiv.org/abs/2506.10910) and [Devstral](https://arxiv.org/abs/2509.25193) start from Mistral's Small and Medium models, and [gpt-oss](https://arxiv.org/abs/2508.10925) brings OpenAI back to open weights.


---

## 6. AI Agents

**Agent** comes from the Latin *agens*, the one who drives or does, from *agere*, to set in motion. The word was in English long before computers: an agent acts **for** someone.

An agent is not a bigger model but a model in a loop:

1. **Read** the situation: the request, and what happened so far.
2. **Choose** an action: answer, or call a tool such as `send_reset_link(email)`.
3. **Run** it, outside the model.
4. **Look** at the result, and start again until the task is done.

The model writes text or a structured tool call; your code checks and runs it.

### Workflows and agents

Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) separates two designs:

| Design | Who decides the next step | Good for | Password example |
| --- | --- | --- | --- |
| **Workflow** | your code, on a fixed path | known steps, predictable cost | check the email, send the link, confirm |
| **Agent** | the model, as it goes | open problems | *"I cannot log in and I do not know why"* |

Start with the simplest design that works: no deep network where a linear model does the job.

### Types of agents

The loop is the same. What changes is how the situation comes in and how the action goes out.

| Agent | Reads | Acts by | The hard part |
| --- | --- | --- | --- |
| **Text** | messages, files | replies and tool calls | staying on task over many steps |
| **Voice** | your speech | speaking, and tool calls | answering fast enough, and being interrupted |
| **Visual** (computer use) | screenshots | mouse clicks and keystrokes | finding the right button, and recovering from a wrong click |
| **Coding** | a repository, test results | editing files, running commands | knowing when it is really done |

The kinds overlap: a coding agent can also take voice and click in a window.

### Voice agents

People take turns with a gap of about [200 milliseconds](https://www.pnas.org/doi/10.1073/pnas.0903616106), and a voice agent is judged against that.

- **Cascade:** speech-to-text (STT) writes down what you said, an LLM answers in text, and text-to-speech (TTS) reads it out. A voice activity detector (VAD) guesses when you stopped talking.
- **Speech-to-speech:** one model takes audio in and gives audio out.

In a cascade delays add up: 300 ms, 500 ms and 200 ms make a full second (illustrative), so real systems **stream**, starting each stage before the last has finished. Speech-to-speech can be quicker and keeps tone of voice; the cascade is easier to debug, and [Deepgram](https://deepgram.com/learn/speech-to-speech-vs-cascade-voice-agent-architecture), which sells speech models, calls it the usual production choice.

### Visual agents

A visual agent reads a screenshot with a **vision-language model (VLM)** and says where to click. It helps when a system has only a window, but a moved button or a popup can break it. [OSWorld](https://arxiv.org/abs/2404.07972) measures it on real desktop tasks. If a programming interface exists, call it.

### Coding agents

A coding agent is the clearest loop with a check: edit, run the tests, read the error, try again. The result is feedback, not training, and an agent that can edit the tests can pass them without fixing anything.

---

## 7. Models Used in Agents

Lists of *"types of LLMs for agents"* circulate widely. The letters mix three different things, size, inputs and method, and are not a standard.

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

So ask which LCM: the second draws pictures and can be a tool, the first is research.

### Small language models

Most calls inside an agent are narrow: classify, pick a tool, extract an email address. A [position paper](https://arxiv.org/abs/2506.02153) from NVIDIA argues that small models suffice for most of them, and LinkedIn describes [distilling a large teacher into small ones](https://venturebeat.com/infrastructure/why-linkedin-says-prompting-was-a-non-starter-and-small-models-was-the) for production.

### Evaluating a small model

Not by size or leaderboard. On real requests kept aside, compare the small model, the large one and the routed system: task success, valid tool arguments, unauthorized actions, the slowest 5% of response times, and cost per successful task, retries and escalations included.

### Example design: a password assistant

```mermaid
flowchart LR
    U["User: I cannot log in"] --> R["SLM: what kind of problem?"]
    R -->|"known: forgot password"| W["Workflow: send reset link"]
    R -->|"unclear"| L["LLM agent: ask, check, decide"]
    L --> H["Human, if unsure or risky"]
```

Frequent cases take cheap fixed code; the reasoning model gets the rest.

### Checks before building an agent

- **What is the baseline?** Would a form and two rules solve it?
- **How do errors add up?** If each step succeeds 95% of the time and steps fail independently, ten steps succeed $0.95^{10}\approx 60\%$ of the time.
- **What can it break?** Reading an account and changing it are not the same permission.
- **How will you know?** Keep real conversations as a test set, and read the failures.

**Next:** part 2 explains how training changes what a model says. Part 3 builds the harness around the agent, and part 4 its loop.

---

## References

- [Qwen3 technical report](https://arxiv.org/abs/2505.09388)
- [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic
- [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153), a position paper
- [Universals in turn-taking in conversation](https://www.pnas.org/doi/10.1073/pnas.0903616106)
- Etymology: [agent](https://www.etymonline.com/word/agent), [token](https://en.wiktionary.org/wiki/token)
- [Switch Transformer](https://arxiv.org/abs/2101.03961) and [Mixtral](https://arxiv.org/abs/2401.04088), on mixtures of experts
- [Refusal is mediated by a single direction](https://arxiv.org/abs/2406.11717)
- [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [distillation](https://arxiv.org/abs/1503.02531)
- [LLM.int8()](https://arxiv.org/abs/2208.07339), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978)
- [Speculative decoding](https://arxiv.org/abs/2211.17192) and [EAGLE](https://arxiv.org/abs/2401.15077)
