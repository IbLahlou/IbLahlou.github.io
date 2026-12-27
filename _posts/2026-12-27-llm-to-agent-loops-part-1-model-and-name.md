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

That is one file. Its name claims to say who made the model, how big it is, how it was trained, what someone changed afterwards and how its numbers are stored. It is an example, and suffixes are conventions, not proof: confirm them in the model cards of the original and of the edited version.

Names were not always like this. In 2018 `bert-base-uncased` named its family, its size and that it ignores capital letters. Then training split into stages and words like `Instruct` appeared, while `7B` or `70B` began to decide whether you could run a model at all. In 2023 open weights spread, and people who had trained none of these models began to tune, merge, edit and compress them. Each left a mark. A name became a record of what was **done** to a model, by several hands.

The [last post]({% post_url 2026-12-26-text-embeddings-and-retrieval-foundations %}) ended with a machine that finds the answer to *"How do I reset my password?"*. Before you ask a model to **do** it, read what you are trusting. We decode the name left to right, then give the model something to act with.

---

## 1. Family and Licence: `Qwen3`

`Qwen3` is a family of large language models (LLMs). The family tells you the maker and, through its licence, your rights.

Two questions are mixed here, what you are licensed to do and how you reach the model. One openly licensed model can also be sold as a hosted service.

| Kind | You get | Example |
| --- | --- | --- |
| [Open source AI](https://opensource.org/ai/open-source-ai-definition) | the right to use, study, modify and share it, with what is needed to modify it: weights, code and information about the data | few models |
| Open weights | the weights, under a standard or a custom licence | Qwen3 and `gpt-oss` (Apache 2.0), Llama 3.3 (custom) |
| Commercial API (application programming interface) | answers, not weights | hosted models |

The **weights** are the numbers learned in training. Having them lets you run and modify the model, not necessarily rebuild it. With an API you need no hardware, but your data leaves your machines and the model can change under you.

---

## 2. Size and Mixture of Experts: `30B-A3B`

About **30 billion** parameters in total, about **3 billion** active for each token. That difference is a **mixture of experts (MoE)**.

A **token**, from the Old English *tācn*, a sign or symbol, is a unit the tokenizer encodes: often a piece of a word, punctuation or a space. In a dense Transformer, every token goes through the same feed-forward weights. Here each such block is split into 128 small experts, and a **router**, a small linear layer, scores them and picks 8 for the current token:

![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_dark.webp){: .dark }
![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_light.webp){: .light }

The point to remember: MoE saves **computation**, not **memory**. The next token may need any expert, so all 30.5 billion numbers must be within reach. Parts can be kept in ordinary memory instead of the graphics processing unit (GPU), at the price of speed.

Other size words: `7B` is 7 billion parameters. `8x7B` is 8 experts built on a 7B design, with a total below 56B because parts are shared. `128K` or `1M` is the context length in tokens. `Mini`, `Pro`, `Flash` or `Turbo` are the vendor's own labels: compare numbers, not adjectives.

---

## 3. Training Stages: `Base`, `Instruct`, `Thinking`

A model is often made in stages, not always all of them or in this order, and the name often says which was the last one. Each stage changes its **policy**: the probability it gives to each possible next token, and so to each possible answer.

1. **Pretraining.** It learns to predict the next token of a huge pile of text. The result, often called `Base`, continues documents. Ask it our question and it may answer, or continue with another question from a forum.
2. **Supervised fine-tuning (SFT).** It learns from example conversations to follow requests.
3. **Preference training.** Judges, people or another model, say which of two answers is better. Reinforcement Learning from Human Feedback (**RLHF**) turns those votes into a score and trains toward it; Direct Preference Optimization (**DPO**) learns from the pairs directly.
4. **Reinforcement learning with verifiable rewards (RLVR).** A program checks the result, such as a passing test, and what works is reinforced.

![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_dark.webp){: .dark }
![Preference training moves probability toward the preferred answers](/assets/img/graphics/post_20/gray/pol_pref_light.webp){: .light }

The figure sorts answers to our question into five kinds, from off topic to flattering and wrong, and shows one stage on invented numbers: outlines before, filled bars after. Why the bars move that way is the whole subject of **part 2**.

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

These words are usually added by a third party, after release. An edited model is a **different model**, with a different author to trust. In our filename the edit is `abliterated`, one of several.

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

For LoRA, with $W$ a weight matrix and $BA$ the product of two thin matrices, the edited weights are $W'=W+BA$.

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

A large **teacher** gives, for each input, a whole distribution over next tokens, and a smaller **student** is trained to match it. This says more than the single right token: *Reset* is almost as good as *Forgot*, and *banana* is not.

With scores $z_i$ and a **temperature** $T$:

$$
p_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad \mathcal L=T^2\,\mathrm{KL}\!\left(p^{(T)}_{\text{teacher}}\,\middle\|\,p^{(T)}_{\text{student}}\right)
$$

![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_dark.webp){: .dark }
![The student's distribution moves toward the teacher's over training steps](/assets/img/graphics/post_20/gray/distill_light.webp){: .light }

This is the [classic method](https://arxiv.org/abs/1503.02531). With language models the word often means something simpler: fine-tune the student on text the teacher wrote. The R1-Distill models are Qwen and Llama models [fine-tuned on 800,000 samples](https://huggingface.co/deepseek-ai/DeepSeek-R1) curated with DeepSeek-R1.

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

The borders belong to this toy model. On yours, draw the same curve with your own test set.

Zeros scattered inside a matrix do not shrink it unless the file format and the runtime skip them. **Structured** pruning removes whole layers, attention heads or hidden dimensions, which gives a truly [smaller model](https://arxiv.org/abs/2310.06694).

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

This one is not a method but a claim about the result. One [well known recipe](https://erichartford.com/uncensored-models) works on the training data instead of the hidden vectors: take an instruction dataset $\mathcal D$, filter out the refusals, and fine-tune the base model on what is left.

$$
\mathcal D'=\{(x,y)\in\mathcal D : y \text{ is not a refusal}\}
$$

![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_dark.webp){: .dark }
![Refusal rate as more refusal examples are filtered from the training data](/assets/img/graphics/post_20/gray/uncens_light.webp){: .light }

What filtering more means depends on where your requests fall. For a password assistant they are mostly harmless, so you gain little, and a request to open someone else's account sits where the model's answer can flip.

Removing refusals from the data removes the useful ones too. A model tagged `uncensored` may come from this, from abliteration or from something else. Only its model card can say.

---

## 5. Quantization and File Format: `Q4_K_M.gguf`

`gguf` is the file format of [llama.cpp](https://github.com/ggml-org/llama.cpp). `Q4_K_M` is one of its recipes for storing each weight in about 4 to 5 bits instead of 16. This is **quantization**, from the Latin *quantus*, how much: a continuous value is allowed only a fixed number of amounts.

### Number types, quantization methods, file formats and runtimes

These words name four different things.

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

### How outliers affect quantization

Quantization snaps each weight to the nearest mark of a ruler. Call $\Delta$ the spacing between marks. The error of a value inside the ruler's range is at most $\Delta/2$. The trouble is the **outlier**: one large value stretches the ruler for everyone.

![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_dark.webp){: .dark }
![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_light.webp){: .light }

So a quantized model can stay fluent and still lose on arithmetic, code or a rarer language. Test it on **your** task.

### Memory needed: weights and KV cache

![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_dark.webp){: .dark }
![File sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_light.webp){: .light }

These are [published file sizes](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF). `Q4_K_M` weighs 17.3 GiB. On top of it comes the **key/value (KV) cache**, what the model keeps about earlier tokens. For one conversation at 16 bits, with 48 layers, 4 key/value heads of size 128 and 2 bytes per number:

$$
2\times48\times4\times128\times2=98{,}304\ \text{bytes per token}
$$

That is 0.75 GiB for 8,192 tokens and 24 GiB for the full 262,144. A 24 GiB card has about 6.7 GiB left after the weights, room for roughly 73,000 tokens before the runtime's own buffers.

### Speculative decoding

`draft` or `EAGLE` (Extrapolation Algorithm for Greater Language-model Efficiency) point to **speculative decoding**. `MTP` (multi-token prediction) can serve it too. The idea: a small predictor proposes several tokens and the large model checks them in one pass. Predictable text, such as code, gains the most.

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

For our password assistant: the instruct model, not abliterated, in the smallest version that passes your own test set at an acceptable speed, with room left for the cache. Accounts are protected by permissions and checks in your code, not by the missing word `abliterated`.

---

## Model Family Tree

You can now read one name. The tree shows where many of them come from.

Some models have known parents, and there are three ways to inherit. A model can **continue** another one, by further training from its weights. It can **reuse the idea of the architecture** and learn everything again from scratch. Or it can be **distilled**, learning to imitate a teacher.

![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_dark.webp){: .dark }
![Family tree of models: versions, reused architecture and distillation](/assets/img/graphics/post_20/gray/tree_light.webp){: .light }

Click the tree to enlarge it. Names and dates come mostly from Wikipedia's [list of large language models](https://en.wikipedia.org/wiki/List_of_large_language_models), with the older BERT family added. That family carries Google's icon because BERT is Google's, but RoBERTa comes from Meta and DeBERTa from Microsoft. It is a selection, not the whole forest. An arrow is drawn only where a source states the link: the model's [paper](https://arxiv.org/abs/2501.12948), its model card or release note, and Wikipedia for ChatGPT. The dashed arrows from the Transformer are the exception: they rest on general knowledge of these models. The faint line under each maker is just its timeline: two neighbours on it are **not** known to descend from each other.

In date order:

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

So an agent is not a bigger model. It is a model placed in a loop:

1. **Read** the situation: the request, and what happened so far.
2. **Choose** an action: answer, or call a tool such as `send_reset_link(email)`.
3. **Run** it, outside the model.
4. **Look** at the result, and start again until the task is done.

In practice the model writes text or a structured tool call, and your code checks and runs that call. In the words of section 3, its policy now covers actions, not only words.

### Workflows and agents

Not everything with a model and tools needs to decide for itself. Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) separates two designs:

| Design | Who decides the next step | Good for | Password example |
| --- | --- | --- | --- |
| **Workflow** | your code, on a fixed path | known steps, predictable cost | check the email, send the link, confirm |
| **Agent** | the model, as it goes | open problems | *"I cannot log in and I do not know why"* |

Their advice is to start with the simplest design that works, and add autonomy only when it measurably helps. As a data scientist you know this rule: do not fit a deep network where a linear model does the job.

### Types of agents

The loop is the same. What changes is how the situation comes in and how the action goes out.

| Agent | Reads | Acts by | The hard part |
| --- | --- | --- | --- |
| **Text** | messages, files | replies and tool calls | staying on task over many steps |
| **Voice** | your speech | speaking, and tool calls | answering fast enough, and being interrupted |
| **Visual** (computer use) | screenshots | mouse clicks and keystrokes | finding the right button, and recovering from a wrong click |
| **Coding** | a repository, test results | editing files, running commands | knowing when it is really done |

These kinds overlap: a coding agent can take voice input and also click in a window. What it reads, what it may do and who decides the next step are three separate design choices.

### Voice agents

People answer each other very fast: the typical gap between two turns of a conversation is around [200 milliseconds](https://www.pnas.org/doi/10.1073/pnas.0903616106). A voice agent is judged against that. There are two ways to build one.

- **Cascade:** speech-to-text (STT) writes down what you said, an LLM answers in text, and text-to-speech (TTS) reads it out. A voice activity detector (VAD) guesses when you stopped talking.
- **Speech-to-speech:** one model takes audio in and gives audio out.

The cascade is like a relay race: each runner adds delay. If transcription takes 300 ms, the model 500 ms and the voice 200 ms, you wait a full second (illustrative numbers), so real systems **stream**, starting each stage before the previous one has finished. Speech-to-speech can be quicker and keeps tone of voice, which a transcript loses. The cascade is easier to debug, because you can read what each stage produced. [Deepgram](https://deepgram.com/learn/speech-to-speech-vs-cascade-voice-agent-architecture), a company that sells speech models, calls the cascade the usual production choice.

### Visual agents

A visual agent gets a picture of a screen and must say where to click. Inside is a **vision-language model (VLM)**: it turns the image into numbers the language part can use, often starting from small patches, next to the words of your request. It helps when a system has no programming interface at all, only a window. It is also fragile: a moved button or a popup changes everything. Benchmarks such as [OSWorld](https://arxiv.org/abs/2404.07972) measure it on real desktop tasks. If an interface exists, call it instead of clicking.

### Coding agents

A coding agent is the clearest case of a loop with a check: it edits a file, runs the tests, reads the error and tries again. The test result is feedback the agent reads while it works. It trains nothing, unlike the check of section 3. Beware: an agent that can edit the tests can make them pass without fixing anything.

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

So an agent *can* be built with an LCM, but ask which one. The second draws pictures, which can be a tool of an agent. The first is a research direction, not something you would ship today.

### Small language models

One agent does not need one model. Most of its calls are narrow and repetitive: classify the request, pick a tool, extract an email address. Researchers at NVIDIA argue in a [position paper](https://arxiv.org/abs/2506.02153) that small models are good enough for most of these calls and much cheaper, with a large model kept for the hard ones. It is an argument, not a measurement on your task.

LinkedIn's engineering teams describe something close: train a large teacher model, then [distill it into small ones](https://venturebeat.com/infrastructure/why-linkedin-says-prompting-was-a-non-starter-and-small-models-was-the) that are fast enough for production.

### Evaluating a small model

Do not choose it by its size or its leaderboard. Keep a set of real requests aside and measure what the system needs: did it pick the right tool, were the arguments valid, was the task finished? Count latency and cost **including** the retries and the calls passed up to the large model. Frequent escalation can erase the savings. Compare the small model, the large one and the routed system on the same held-out requests, and record task success, unauthorized actions, the slowest 5% of response times, and the cost per successful task, retries and escalations included.

### Example design: a password assistant

```mermaid
flowchart LR
    U["User: I cannot log in"] --> R["SLM: what kind of problem?"]
    R -->|"known: forgot password"| W["Workflow: send reset link"]
    R -->|"unclear"| L["LLM agent: ask, check, decide"]
    L --> H["Human, if unsure or risky"]
```

The easy and frequent case goes through cheap fixed code. The model that reasons is kept for the cases that need it.

### Checks before building an agent

Questions a data scientist should ask, the same as for any system in production:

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
