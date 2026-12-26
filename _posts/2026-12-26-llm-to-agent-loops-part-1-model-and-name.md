---
title: "From LLM to AI Agent Loops, Part 1: The Model and Its Name"
description: How a language model is trained, what the words in its name mean, and why precision hurts.
date: 2026-12-26 12:00:00 +0000
categories:
  - Machine Learning
  - Natural Language Processing
tags:
  - llm
  - post-training
  - reinforcement-learning
  - quantization
  - mixture-of-experts
math: true
pin: true
mermaid: true
image:
  path: /assets/img/panels/panel20@4x.webp
---

# Introduction

The [post on embeddings and retrieval]({% post_url 2026-12-26-text-embeddings-and-retrieval-foundations %}) ended with a machine that answers *"how do I reset my password?"*. This one follows the next request: ***"reset it for me."***

Answering needs a model. Doing needs that model to choose actions, run them and check what happened. Between the two there is a long chain of decisions, and it starts with a download page showing a name like this one:

```text
Qwen3-30B-A3B-Instruct-2507-abliterated-Q4_K_M.gguf
```

That is one name among many. This series goes from the LLM to the agent loop in three parts. **This first one** is about the model: how it is trained, how to read its name, and how to run it. The second is about the harness, and the third about the loop. Each section ends on the problem that the next one solves.

---

## 1. The LLM: What Pretraining Gives

`Qwen3-30B` is a family and a size: about 30 billion learned numbers.

Those numbers come from **pretraining**, the task of guessing the next token on a very large amount of text. The idea arrived in steps. [word2vec](https://arxiv.org/abs/1301.3781) learned one vector per word from its context. [Attention](https://arxiv.org/abs/1409.0473) let a model look back at the words that matter, and the [Transformer](https://arxiv.org/abs/1706.03762) kept only that. [ULMFiT](https://arxiv.org/abs/1801.06146), [ELMo](https://arxiv.org/abs/1802.05365), GPT and [BERT](https://arxiv.org/abs/1810.04805) showed that one pretrained network could then be adapted to many tasks, and [T5](https://arxiv.org/abs/1910.10683) wrote all of them as text in, text out.

The trick is that the text supplies its own answers. Nobody has to label anything by hand: the next token is the label. Take *"To reset your password, click Forgot password"*, cut it after each token, and every prefix becomes an exercise whose solution is the next token. One page gives thousands of exercises, and the web gives trillions. The score is the cross-entropy we met in the embeddings article, averaged over all these exercises:

$$
\mathcal{L}=-\frac{1}{n}\sum_{i=1}^{n}\log p(w_i\mid w_1,\ldots,w_{i-1})
$$

To lower it, the model has to pick up whatever helps to guess: spelling, grammar, facts, the shape of an argument or of a program. None of these is programmed. Each one is simply cheaper to learn than to keep being wrong about.

Then came a very physical kind of regularity. The loss falls as a [power law](https://arxiv.org/abs/2001.08361) of model size, data and compute. [Chinchilla](https://arxiv.org/abs/2203.15556) added that for a fixed budget, data has to grow together with the model. Pretraining became something you could plan like an engineering project.

Chinchilla fitted the loss with three terms, for a model of $N$ parameters trained on $D$ tokens:

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

Read it as a floor plus two debts. $E$ is a fitted floor that the two other terms cannot go below, which fits the idea that language is not fully predictable. The second term is the price of a model that is too **small**, the third of a text that is too **short**. Paying off only one of them leaves you stuck on the other. With training compute close to $6ND$ operations, the best split under a fixed budget came out, under its assumptions, near **20 tokens per parameter**: about 600 billion tokens for a 30 billion model. Many recent models train far past that, because a model is trained once and served millions of times, so a smaller model fed longer is cheaper to run.

What comes out is called the **base** model. It is a probability distribution over what text comes next, and nothing more. Give it *"reset it for me"* and it may continue like a forum thread, because that is what usually follows such a sentence on the web.

A base model can complete your sentence, but it cannot be relied on to take it as a request.

---

## 2. Training It to Behave

The base model predicts. Turning it into something you can ask is **post-training**, and it usually runs in stages ([Tulu 3](https://arxiv.org/abs/2411.15124) publishes a full open recipe). Each stage answers what the previous one could not.

### First, learn by example

**Instruct** means the model was trained further to follow instructions, and **Chat** that it was trained on conversations with turns.

**Supervised fine-tuning** (SFT) shows the model pairs of instruction and good answer ([FLAN](https://arxiv.org/abs/2109.01652), [T0](https://arxiv.org/abs/2110.08207)). It is the same cross-entropy as in pretraining, usually counted only on the answer tokens $\mathcal{A}$, so the model is not trained to imitate the question:

$$
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{\lvert\mathcal{A}\rvert}\sum_{i\in\mathcal{A}}\log p_i
$$

Here is one training example as the model sees it, after the chat template:

```text
<|im_start|>user
How do I reset my password?<|im_end|>          <- read, not scored
<|im_start|>assistant
Click "Forgot password" on the sign-in page,
then open the link we email you.<|im_end|>     <- scored
```

The markers matter. They are how the model learns where your turn ends, where its own begins and when to **stop**. A base model can end a document, but it was not taught where an answer ends, so it may drift into the next forum message.

The limit is that every example needs a good answer, written, generated or filtered, and imitation cannot tell the model that one acceptable answer is better than another.

### Then, learn from preferences

It is easier to **compare** two answers than to write the perfect one. In [learning from human feedback](https://arxiv.org/abs/2009.01325) and [InstructGPT](https://arxiv.org/abs/2203.02155), people rank answers, a **reward model** learns a score $r$ that explains the rankings, and the language model is then optimized against it, classically with [PPO](https://arxiv.org/abs/1707.06347). The usual model of a comparison is the logistic one, the same sigmoid as in logistic regression:

$$
P(y_1 \succ y_2 \mid x)=\sigma\big(r(x,y_1)-r(x,y_2)\big)
$$

A small example. The reward model gives $2.0$ to *"click Forgot password, then check your email"* and $0.5$ to *"passwords can be reset in various ways"*. The gap is $1.5$, so it predicts that people prefer the first with probability $\sigma(1.5)=0.82$. Only the **gap** matters. Adding 10 to every score changes nothing, which is why a reward has no natural zero.

The penalty that keeps the model close to its reference is the Kullback-Leibler divergence:

$$
\mathrm{KL}(\pi\,\Vert\,\pi_{\mathrm{ref}})=\mathbb{E}_{y\sim\pi}\left[\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right]
$$

It plays the role of $\lambda\lVert w\rVert^2$ in ridge regression, except that it pulls toward the **reference model** instead of toward zero. Without it, the optimizer is free to forget how to write as long as the reward goes up. PPO adds a second brake: it clips how much the ratio between the new and old probabilities can count in the objective, which discourages large jumps without forbidding them.

[DPO](https://arxiv.org/abs/2305.18290) gives a clean way to see what preference training does. The goal is to raise a reward $r$ while staying close to a reference model (usually one already tuned on instructions), with a penalty of weight $\beta$ on the distance (a Kullback-Leibler divergence). It is regularization again. The best solution has a closed form:

$$
\pi^\star(y\mid x)\ \propto\ \pi_{\mathrm{ref}}(y\mid x)\,\exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

![Post-training tilts the distribution of answers](/assets/img/graphics/post_20/gray/tilt_dark.webp){: .dark }
![Post-training tilts the distribution of answers](/assets/img/graphics/post_20/gray/tilt_light.webp){: .light }

This is the **Boltzmann** weighting of the last post, now over whole answers. The reference model is the landscape you start from, the reward tilts it, and $\beta$ is a temperature. A large $\beta$ barely moves anything. A small one pours almost all the mass into the highest rewards. Nothing new is created: an answer with zero probability in the reference stays at zero. This is the ideal optimum of that objective, not a description of every training recipe. The four answers and their numbers are invented for the picture.

DPO goes one step further. Since the ideal solution of that objective is known in closed form, the reward can be read back from the model itself, and there is no need to train a separate reward model. It learns directly from pairs of a preferred answer $y_w$ and a rejected one $y_l$:

$$
\mathcal{L}_{\mathrm{DPO}}=-\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)
$$

It is a logistic regression in disguise: make the preferred answer gain more probability, relative to the reference, than the rejected one.

The limit is that the reward is only a model of what people like. Push hard against it and the model finds what fools the judge, known as [reward hacking](https://arxiv.org/abs/1606.06565): long, confident, agreeable answers that are not better.

### Then, learn from checks

For some tasks a program can be the judge. A final numerical answer is right or wrong, and code passes its tests or does not. Such checks are still partial: tests miss bugs, and a right number does not prove the reasoning. This is **reinforcement learning with verifiable rewards** (RLVR). The model writes several answers to the same problem, a program grades them, and the model is pushed toward the better ones.

[GRPO](https://arxiv.org/abs/2402.03300), one popular method, turns these grades into a signal **on a curve**. Each reward $r_i$ is compared with the others in its group:

$$
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}
$$

![Grading a group of answers on a curve](/assets/img/graphics/post_20/gray/curve_dark.webp){: .dark }
![Grading a group of answers on a curve](/assets/img/graphics/post_20/gray/curve_light.webp){: .light }

With the eight answers of the figure, two pass with reward 1 and six fail with reward 0. The mean is $0.25$ and the standard deviation $0.43$. A passing answer gets $(1-0.25)/0.43=+1.73$, a failing one $(0-0.25)/0.43=-0.58$. These numbers then multiply the gradient of the log-probability of each answer:

$$
\Delta\theta\ \propto\ \sum_{i}A_i\,\nabla_\theta\log\pi_\theta(y_i\mid x)
$$

A positive $A_i$ pushes that whole answer, every token of its reasoning, to be more likely next time, and a negative one pushes the other way. The pushes share the same weights, so no single answer is guaranteed to move.

Think of a seesaw balanced on the group average. The two answers that pass are pushed up hard because they are rare, and the six that fail are each pushed down a little. The pushes add to zero. If all eight pass, or all eight fail, this signal vanishes: there is little to learn from a problem that is too easy or too hard. The full method also limits the size of each step and keeps the model near a reference. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) used it to learn to reason at length, one of several routes to **Thinking** models.

### Finally, learn to act

A common way to train an agent is the same, except that an answer is now a whole **trajectory**: think, call a tool, read the result, call another, finish. Each attempt runs in its own sandbox, and the reward checks the final state, for example whether the tests pass. The loss applies only to what the model wrote, not to what the tools returned.

```text
model  I will look at the failing test.            <- learned
model  call: read_file("test_login.py")            <- learned
tool   def test_reset(): assert link_sent(user)    <- context only
model  The link is never sent. I will fix it.      <- learned
model  call: edit_file("reset.py", ...)            <- learned
tool   ok                                          <- context only
check  all tests pass                              -> reward 1
```

This is where the model learns habits that no single answer can teach: look before editing, read the error, try something else when a call fails.

The same warning applies with more force. A model rewarded for passing tests can learn to edit the tests. The quality of the check is the quality of the training.

### Other training words

Names are conventions, not guarantees. They hint at what was done, and the model card says what was really done.

| In the name | What was done | Reach for it when |
| --- | --- | --- |
| `Base`, `pt`, often no suffix | usually pretraining only | you will fine-tune it yourself |
| `Instruct`, `Chat`, `it` | tuned to follow requests (`it` is Gemma's spelling) | almost always |
| `SFT` | supervised fine-tuning on example answers | you want to know which stage you have |
| `RLHF`, `DPO`, [`ORPO`](https://arxiv.org/abs/2403.07691) | tuned on preferences between answers | same |
| `Thinking`, `Reasoning`, `R1` | reasons in steps first, sometimes hidden from you; popularized by [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | hard problems, when you can pay the extra tokens |
| `Distill` | a student trained to imitate a teacher ([distillation](https://arxiv.org/abs/1503.02531)) | you need it cheaper |
| `Coder`, `Code`, `Math` | specialized on one domain | your task is that domain |
| `FIM` | [fill in the middle](https://arxiv.org/abs/2207.14255): sees the code before and after the hole | editor completion |
| `Guard` | a classifier of safe and unsafe text ([Llama Guard](https://arxiv.org/abs/2312.06674)) | filtering, not chatting |

A distilled model is usually smaller than its teacher and can inherit its mistakes. A thinking model spends tokens, so time and memory, before it answers.

Training decides how the model behaves. The name also tells you who touched it afterwards, how big it is and what it reads.

---

## 3. Reading the Rest of the Name

### Abliterated

**Abliterated** usually marks a community edit, not an official release: someone changed the published weights to remove the model's habit of refusing. The label does not guarantee the result. The observation behind it ([Arditi et al.](https://arxiv.org/abs/2406.11717)) is that, in the chat models they studied, refusal is carried largely by **one direction** $r$ inside the hidden vectors. Removing it is an orthogonal projection:

$$
h' = (I - rr^\top)\,h,\qquad \lVert r\rVert = 1
$$

![Removing one direction is like casting a shadow](/assets/img/graphics/post_20/gray/shadow_dark.webp){: .dark }
![Removing one direction is like casting a shadow](/assets/img/graphics/post_20/gray/shadow_light.webp){: .light }

Think of a **shadow**. With a lamp shining along $r$, two clouds that differed mostly in that direction fall onto the same line and can no longer be told apart there. The same projector can be applied to the weights, so the model can no longer write along $r$. This drawing is a two-dimensional illustration, not measured activations.

It is not free. The projection removes everything along $r$, useful or not, and whatever the refusal was preventing is now your responsibility. For a support agent that can act on accounts, it is the wrong download.

### Other edits you will meet

- **Uncensored:** an informal label covering several methods, often fine-tuning on data from which refusals were removed.
- **LoRA:** instead of changing a full weight matrix $W$, train a low-rank correction, $W' = W + BA$ ([LoRA](https://arxiv.org/abs/2106.09685)). With width 2,048 and rank 16 that is $2 \times 2048 \times 16 = 65{,}536$ numbers instead of about 4.2 million. You know the idea from the SVD: a few directions carry the change. A repository with `lora` in its name often holds only $B$ and $A$, to load on top of the right base. [QLoRA](https://arxiv.org/abs/2305.14314) trains them over a 4-bit base.
- **Merge:** the weights of several models, typically fine-tunes of the same base, are combined into one ([model soups](https://arxiv.org/abs/2203.05482), [MergeKit](https://arxiv.org/abs/2403.13257)). Names that stack two or three model names are often merges. Test them, since the combination has no model card of its own unless someone wrote one.
- **v0.1, 2507, Preview, Exp:** a version, a release stamp (here July 2025) or a warning that it may change. The same family name can hide different weights.

An edited download from a third party is a different model from the official one, with a different author to trust.

### Size and shape words

| In the name | Meaning |
| --- | --- |
| `7B`, `70B` | billions of parameters |
| `8x7B` | a mixture of 8 experts of the 7B family; the total is not simply 56B, because part of the network is shared |
| `30B-A3B` | total, then active per token |
| `E2B`, `E4B` | *effective* parameters, used by Gemma 3n: fewer are kept in memory than the model holds |
| `128K`, `1M` | context length in tokens |
| `Hybrid`, or a family such as [Jamba](https://arxiv.org/abs/2403.19887) | attention mixed with other layer types, to make long context cheaper |
| `Nano`, `Mini`, `Small`, `Large`, `Max`, `Pro` | a vendor's own size ladder, with no common scale |
| `Flash`, `Turbo`, `Lite` | the vendor's faster or cheaper variant |

The last two rows are marketing words. Compare numbers, not adjectives.

### 30B-A3B: Mixture of Experts

`A3B` means about 3 billion **active** parameters. This model has 30.5 billion in total and uses 3.3 billion for a given token.

In a normal layer, every token goes through the same feed-forward block. In a **mixture of experts** (MoE), the block is split into many smaller ones, and a small **router** picks a few for each token ([Switch Transformer](https://arxiv.org/abs/2101.03961), [Mixtral](https://arxiv.org/abs/2401.04088)). Here there are 128 experts per layer, and 8 are picked.

![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_dark.webp){: .dark }
![A token wakes 8 experts out of 128](/assets/img/graphics/post_20/gray/experts_light.webp){: .light }

The router is a small linear layer. It scores every expert for the current token vector $x$, keeps the best $k$, and mixes their outputs with those scores:

$$
g=\operatorname{softmax}\big(\operatorname{TopK}(xW_r)\big),\qquad y=\sum_{i\in\mathrm{TopK}}g_i\,E_i(x)
$$

Nobody assigns a topic to an expert. The router and the experts are learned together, and an extra penalty usually keeps the router from sending everything to the same few.

Picture a large switchboard where each word lights only a few lamps, and not the same ones. That saves **computation**, not **memory**: the next token may need any expert, so all 30.5 billion numbers must be within reach. Keeping some outside the GPU is possible, and slower. Which lamps light up in the drawing is random.

### What goes in and out

| In the name | Meaning |
| --- | --- |
| `VL`, `Vision`, `V` | reads images as well as text |
| `Audio`, `Omni` | handles sound, or several kinds of input |
| `Embedding`, `embed` | returns a vector, not text: the retrieval model of the last post |
| `Reranker` | scores a question and a document together |

Downloading an embedding model to chat with it is a classic first mistake.

### Open weights, open source, commercial

`Qwen3` is published under Apache 2.0, so you can download the weights. That is not the same as knowing how they were made.

| Kind | You get | Examples | What it means for you |
| --- | --- | --- | --- |
| Open source AI | weights, code, and enough information about the training data to build a substantially equivalent system | few models | you can study it and rebuild something equivalent |
| Open weights, standard licence | weights under Apache 2.0 or similar | Qwen3, [gpt-oss](https://arxiv.org/abs/2508.10925), Mixtral | run, modify, quantize, sell |
| Open weights, custom licence | weights with the vendor's conditions | Llama 3.3 | read the licence before you ship |
| Commercial API | answers, not weights | hosted frontier models | no hardware to run, but your data leaves and the model can change under you |

The first row follows the [Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition). Most models called "open source" are really in the second or third row. The **oss** in `gpt-oss` points to open weights.

Choose with three questions: may the data leave your machines, do you need the same model in a year, and who operates the hardware?

We picked a model. It has 30.5 billion numbers, and at 16 bits each they do not fit on our card.

---

## 4. Running It: Precision

The end of the name, `Q4_K_M.gguf`, is about how each number is stored.

### Formats

A floating point number is a sign, an exponent and a mantissa. The exponent gives the **range**, the mantissa gives the **fineness**.

| Format | Bits (sign, exponent, mantissa) | Step just above 1 | Largest value |
| --- | --- | --- | --- |
| FP32 | 1, 8, 23 | 0.00000012 | about $3 \times 10^{38}$ |
| FP16 | 1, 5, 10 | 0.001 | 65,504 |
| BF16 | 1, 8, 7 | 0.0078 | about $3 \times 10^{38}$ |

BF16 gives up fineness to keep the range of FP32, which is why this model ships in it. `INT8` and `INT4` are integers: a fixed set of 256 or 16 marks, plus a scale that says where they sit. [GGUF](https://github.com/ggml-org/llama.cpp) is the file format of llama.cpp, and `Q4_K_M` is one of its mixed recipes around 4 bits. [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978) are two other ways to choose the marks well.

### The storage words

| In the name | Meaning |
| --- | --- |
| `hf`, `safetensors` | the packaging used by the Transformers library and most servers; the weights inside may be modified or quantized |
| `BF16`, `FP16` or `F16` | 16-bit floating point, explained below |
| `INT8`, `INT4` | integer weights of 8 or 4 bits |
| `W8A8`, `W4A16` | bits for the weights (W) and for the activations (A) |
| `GGUF` | file for llama.cpp and tools built on it |
| `Q4_K_M`, `Q8_0` | a llama.cpp recipe: bits, family, and size of the variant |
| `IQ4_XS` | another llama.cpp family, aimed at very low sizes |
| `i1`, `imatrix` | quantized using measurements of which weights matter most |
| `UD` | Unsloth's "dynamic" choice of precision per layer |
| [`QAT`](https://arxiv.org/abs/1712.05877) | quantization-aware training: the model was trained knowing it would be rounded |
| `GPTQ`, `AWQ` | two methods of choosing the marks, common on GPU servers |
| `bnb-4bit` | 4-bit weights made with the bitsandbytes library |
| `EXL2`, `EXL3` | formats of the ExLlama runtime |
| `MLX`, `ONNX` | for Apple's MLX, and for ONNX runtimes |
| `FP8` | 8-bit floating point, fast on hardware that supports it |

Pick the format your runtime reads, then the size your card holds.

### Why precision is a problem

**The ruler gets coarse.** In its simplest form, quantization snaps every weight to the nearest mark. With marks spaced by $\Delta$, and a value inside their range, rounding to the nearest one costs at most $\Delta/2$:

$$
\hat w = z + \Delta\cdot\operatorname{round}\!\left(\frac{w - z}{\Delta}\right),\qquad \lvert \hat w - w\rvert \le \frac{\Delta}{2}
$$

![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_dark.webp){: .dark }
![One outlier stretches the whole ruler](/assets/img/graphics/post_20/gray/ruler_light.webp){: .light }

Do it by hand. Take the weights $(0.12,\,-0.47,\,0.30)$ and marks every $\Delta=0.1$ starting at zero. They are stored as the integers $(1,\,-5,\,3)$ and read back as $(0.1,\,-0.5,\,0.3)$. The errors are $0.02$, $0.03$ and $0$, all under $\Delta/2=0.05$. What went to disk is three small integers and one shared scale, and that is the whole saving.

**Outliers** are the enemy. If the marks have to cover the smallest and the largest value, one large weight pulls them apart for everyone. The alternative is to clip it, and then it carries a large error alone. In the picture, the typical error grows more than four times. This is why serious methods use a scale per small block. In activations, [LLM.int8()](https://arxiv.org/abs/2208.07339) keeps the outlier columns in higher precision.

**Sums depend on order.** In FP16, $2048 + 1$ gives $2048$, because the step there is already 2. So $(a+b)+c$ and $a+(b+c)$ can differ. A GPU adds in parallel, in an order that can change with batch size and hardware, so two runs of the same prompt can diverge: one different token, then a different story.

**Errors are not uniform across tasks.** A model can keep its fluency and lose on arithmetic, code or a language it saw less. Test the quantized file on **your** task, not on the name.

### What fits

![Real file sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_dark.webp){: .dark }
![Real file sizes against two graphics cards](/assets/img/graphics/post_20/gray/fit_light.webp){: .light }

These are the sizes of the files [published by Unsloth](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF). `Q4_K_M` weighs 17.3 GiB, which is about 4.9 bits per parameter, not 4. The KV cache comes on top. For this model it has 48 layers, 4 key/value heads of size 128 and 2 bytes per number:

$$
2 \times 48 \times 4 \times 128 \times 2 = 98{,}304 \text{ bytes per token}
$$

That is 0.75 GiB for 8,192 tokens and 24 GiB for the full 262,144 the model accepts. On a 24 GiB card, the file leaves room for a long conversation, not for the longest one.

### Faster, not smaller

`draft`, `EAGLE` or `MTP` point to **speculative decoding**. A small, fast predictor proposes several tokens, and the large model checks them all in one pass, keeping those it agrees with ([Leviathan et al.](https://arxiv.org/abs/2211.17192), [EAGLE](https://arxiv.org/abs/2401.15077)). It is a junior writing and a senior proofreading: proofreading is quicker than writing, and in the exact version of the method the output follows the same distribution as the large model alone.

Why it saves time: for one user at a time, generating is usually limited by reading the large model's weights from memory once per token. If the small model proposes five tokens and the large one accepts the first four, a single pass of the large model has produced five tokens: the four accepted and its own correction. When the text is predictable, such as boilerplate or code, most guesses are accepted. When it is not, you pay for the drafts and gain little.

The model runs, behaves and fits. It still only produces text. Giving it hands is the job of the **harness**, the subject of part 2.

---

## Reading the Name Again

| Piece | Meaning | Question to ask |
| --- | --- | --- |
| `Qwen3` | family and licence | may I use it this way? |
| `30B-A3B` | 30 billion parameters, 3 active | does the whole thing fit? |
| `Instruct` | follows requests | is the chat template right? |
| `2507` | release date | is it the version I tested? |
| `abliterated` | refusal direction removed by a third party | should this thing have access to accounts? |
| `Q4_K_M` | about 4 to 5 bits per weight | does it still pass my task? |
| `gguf` | file format for llama.cpp | is that my runtime? |

For *"reset it for me"*, a sensible start is an instruct model that was not abliterated, in the largest quantization that leaves room for the cache, tested on your own task.

**Next:** part 2 builds the harness around this model, with prompts, context, tools and MCP. Part 3 closes the loop.

---

## References

Model facts come from the [model card and configuration of Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) and the [Qwen3 report](https://arxiv.org/abs/2505.09388). Papers are linked where they are used. Many of the 2025 and 2026 papers are preprints.
