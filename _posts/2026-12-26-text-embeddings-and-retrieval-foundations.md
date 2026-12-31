---
title: Text Embeddings and the Foundations of Retrieval
description: How words become vectors, how models learn them, and what it takes to serve and search them.
date: 2026-12-26
categories:
  - Machine Learning
  - Natural Language Processing
tags:
  - embeddings
  - bert
  - gpt
  - kv-cache
  - rag
math: true
mermaid: true
image:
  path: /assets/img/panels/panel19@4x.webp
audio: /assets/audio/text-embeddings-and-retrieval-foundations.mp3
listen_summary: "A 7-minute talk, not the article itself"
---

# Introduction

Representing words by numbers started with counting which words appear together. In 2013, **word2vec** made learned word vectors practical. The **Transformer** (2017) built contextual representations with attention, and **BERT** and **GPT** (2018) established two influential training approaches.

This post follows one question: you type *"how do I reset my password?"*, and the answer sits in one paragraph of a help page the model has never seen. How does a machine find that paragraph and answer from it? Each part below ends on the problem that the next one solves.

---

## 1. Words Become Vectors

A machine cannot compare the words of your question with the words of the help page until they are numbers.

A text becomes a sequence of token IDs $t_1,\ldots,t_T$. Tokens can be words or word pieces. An **embedding lookup** selects one learned row for each ID:

$$
X_{i,:}=E_{t_i,:}
$$

Read it as: row $i$ of $X$ is a copy of one row of the big table $E$, the row of token number $t_i$. $E$ has $V$ rows (one per token of the vocabulary) and $d$ columns (the length of a vector).

**Example:** with 50,000 tokens and vectors of 768 numbers, $E$ holds about 38 million numbers. A sentence of 6 tokens picks 6 rows, so $X$ is a small table of 6 rows and 768 columns.

This is equivalent to multiplying a one-hot token representation by $E$, but implementations gather rows directly. The coordinates are learned features; individual dimensions generally have no assigned interpretation.

![Related items sit close, unrelated ones far apart](/assets/img/graphics/post_19/gray/embedding_space_dark.webp){: .dark }
![Related items sit close, unrelated ones far apart](/assets/img/graphics/post_19/gray/embedding_space_light.webp){: .light }

On the left, each token picks its row of numbers. On the right, *cat* and *dog* point almost the same way (0.96), while *car* is unrelated to *cat* (0.00). The numbers are chosen for the example.

The underlying idea is the **distributional hypothesis**: words used in similar contexts tend to have similar meanings. Classical distributional methods counted neighboring words, producing long, sparse rows. word2vec replaced those counts with compact vectors learned through context prediction. **GloVe** also learns dense vectors, using aggregate co-occurrence statistics.

Static embeddings assign one vector to each vocabulary item. The river *bank* and financial *bank* therefore share a representation. Contextual models solve this limitation by computing a different output vector from the surrounding text. The lookup remains static; the layers above it supply context.

One vector per word is not enough: *reset my password* and *reset my router* need different vectors for *reset*. A word has to look at its neighbors.

---

## 2. Words Read Their Context

Attention came from machine translation, where a decoder needed selective access to encoder outputs instead of one compressed sentence vector. The Transformer made attention the main sequence operation.

### Query, key and value

Each head turns $X$ into three new tables:

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

where $W_Q$, $W_K$ and $W_V$ are tables of learned numbers. $Q$ holds what each token is looking for, $K$ what each token can be found by, and $V$ what it gives when chosen.

**Example:** for our 6 tokens with heads of width 64, each of $Q$, $K$ and $V$ has 6 rows and 64 columns.

### From scores to shares

**Scaled dot-product attention** is:

$$
A=\operatorname{softmax}_{\mathrm{row}}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),
\qquad O=AV
$$

Step by step: $QK^\top$ compares every query with every key and gives one score per pair of tokens. $\sqrt{d_k}$ keeps the scores small. $M$ forbids some pairs, by adding minus infinity to their score. **softmax** turns each row of scores into percentages, and $AV$ mixes the values with those percentages.

**Example:** *sat* gives the scores 2, 1 and 0 to *cat*, *mat* and *the*. Softmax turns them into 0.67, 0.24 and 0.09, and the new *sat* is the average of the three values with those weights.

![Attention as a centre of mass](/assets/img/graphics/post_19/gray/mass_dark.webp){: .dark }
![Attention as a centre of mass](/assets/img/graphics/post_19/gray/mass_light.webp){: .light }

Read the weights as **masses** placed on the values: the output is their centre of mass, the point where the triangle would balance. Masses are positive, so attention can never leave the triangle. It blends what is there and cannot extrapolate. A least squares fit (the pseudo-inverse) is allowed negative weights, like a balloon pulling upward, so its answer can fly outside.

The temperature behaves like a physical one, since softmax is the **Boltzmann distribution** with energy equal to minus the score. When hot, the system ignores the energy differences and spreads everywhere. When cold, it falls into the lowest energy state, here *cat*. The numbers of the fourth panel are made up to show the sign.

### Heads, layers and the Transformer

**Multi-head attention** learns several sets of projections:

$$
\operatorname{MHA}(X)=\operatorname{Concat}(O_1,\ldots,O_h)W_O
$$

**Concat** means putting the outputs side by side, and $W_O$ mixes them.

**Example:** 12 heads that each output 64 numbers give $12 \times 64 = 768$ numbers per token, the same width we started with.

Heads can represent different relations without forcing them through one attention distribution. Position information is also necessary: attention alone does not encode sequence order. Models introduce positions through embeddings or position-dependent attention operations.

The original Transformer used **sinusoidal encodings**, added to the token embeddings:

$$
\mathrm{PE}_{(p,2i)}=\sin\left(\frac{p}{10000^{2i/d}}\right),\qquad
\mathrm{PE}_{(p,2i+1)}=\cos\left(\frac{p}{10000^{2i/d}}\right)
$$

where $p$ is the position of the token and $i$ numbers the pairs of columns. **Example:** the first pair is $(0, 1)$ at position 0 and about $(0.84, 0.54)$ at position 1. Each position gets its own signature, and neighbors get similar ones. Later models often learn the positions, or move them inside attention as relative or rotary schemes, mainly to behave better on long sequences.

![Positions written as clock hands](/assets/img/graphics/post_19/gray/clocks_dark.webp){: .dark }
![Positions written as clock hands](/assets/img/graphics/post_19/gray/clocks_light.webp){: .light }

Each pair (sine, cosine) is one **clock hand**. Fast hands tell neighbors apart, like a second hand. Slow hands barely move over a sentence and tell far away regions apart, like an hour hand. Moving $k$ tokens forward turns every hand by a fixed angle, wherever you started, so a relative distance is simply a rotation. The speeds shown are those of a vector of 8 numbers.

One original-style, post-normalization layer is:

$$
U=\operatorname{LN}(X+\operatorname{MHA}(X)),\qquad
Y=\operatorname{LN}(U+\operatorname{FFN}(U))
$$

$$
\operatorname{FFN}(U)=\phi(UW_1+b_1)W_2+b_2
$$

Physically, attention is the only step where tokens **interact**. The FFN then moves each token on its own, like a force field that depends only on where the token stands. $W_1$ lifts it into a larger space (often 768 to 3,072 numbers), $\phi$ folds that space, and $W_2$ projects it back.

![What a feed-forward block does to space, with and without the shortcut](/assets/img/graphics/post_19/gray/sheet_dark.webp){: .dark }
![What a feed-forward block does to space, with and without the shortcut](/assets/img/graphics/post_19/gray/sheet_light.webp){: .light }

Picture the space of token vectors as a rubber sheet. The FFN alone can squash and fold it, and after many such layers, distinct points would be hard to separate again. With the shortcut $U + \mathrm{FFN}(U)$, each layer only **pushes** the points a little from where they were, so depth becomes a path made of small steps. This drawing uses random weights on a flat sheet with a small correction, and leaves the normalization out.

**Layer normalization** (LN) keeps the pattern of a token vector and forgets its offset and its size:

$$
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu(x)}{\sqrt{\sigma^2(x)+\epsilon}}+\beta
$$

Subtracting the average $\mu$ is an orthogonal projection onto the plane perpendicular to $(1,\ldots,1)$. Dividing by the spread $\sigma$ ($\epsilon$ only avoids dividing by zero) puts every token at the same distance from the origin. $\gamma$ and $\beta$ then let the model stretch and shift the result.

**Example:** $(2, 4, 6)$ has average 4 and spread 1.63, so it becomes $(-1.22, 0, 1.22)$.

![Layer normalization on vectors of 3 numbers](/assets/img/graphics/post_19/gray/norm_cloud_dark.webp){: .dark }
![Layer normalization on vectors of 3 numbers](/assets/img/graphics/post_19/gray/norm_cloud_light.webp){: .light }

Like a photo where brightness and contrast are reset, only the pattern survives. The colors follow each token from start to end: its **direction** on the circle is kept, everything else is erased. With $d$ numbers, the circle becomes a sphere of $d-1$ dimensions.

Many models normalize before each sublayer instead. Stacking layers builds the Transformer; full attention's token-pair computation grows quadratically with sequence length.

Every table $W$ in this section starts filled with random numbers, so at first the words look at each other at random. The model has to learn where to look.

---

## 3. Learning by Guessing Words

The attention mask and training target determine what a Transformer learns.

| Family | Visible context | Training task |
| --- | --- | --- |
| GPT | Current and preceding tokens | Predict next token |
| BERT | Both directions | Recover selected tokens |

GPT's **causal mask** blocks future positions. BERT uses bidirectional context, so ordinary next-token training would expose the answer. Its masked-language objective selects 15% of tokens: 80% of those are replaced by `[MASK]`, 10% by random tokens and 10% remain unchanged. The mixture reduces dependence on a marker usually absent downstream.

![Causal and bidirectional context](/assets/img/graphics/post_19/gray/gpt_vs_bert_dark.webp){: .dark }
![Causal and bidirectional context](/assets/img/graphics/post_19/gray/gpt_vs_bert_light.webp){: .light }

In the figure, GPT at *sat* sees *the*, *cat* and itself. BERT, at the hidden word, sees the whole sentence on both sides.

The original GPT uses **BPE**, while BERT uses **WordPiece**. BERT also adds `[CLS]`, sentence separators `[SEP]`, and segment embeddings distinguishing sentence segments. See [the text operations post]({% post_url 2024-09-28-text-operations %}) and [the encoding post]({% post_url 2026-02-26-Encoding-in-Machine-Learning %}).

### From a vector to the next word

The last hidden vector becomes vocabulary **logits**:

$$
z=h_TW_{\mathrm{vocab}}+b,\qquad
p_j=\frac{\exp(z_j/\tau)}{\sum_{k=1}^{V}\exp(z_k/\tau)}
$$

Here $h_T$ is the vector of the last token, $z$ holds one score (a **logit**) per word of the vocabulary, $p_j$ is the probability of word $j$, and $\tau$ is the **temperature**.

**Example:** after *the cat sat on the*, the scores of *mat*, *sofa* and *moon* are 2, 1 and 0:

| Temperature | mat  | sofa | moon |
| ----------- | ---- | ---- | ---- |
| 0.5         | 0.87 | 0.12 | 0.02 |
| 1           | 0.67 | 0.24 | 0.09 |
| 2           | 0.51 | 0.31 | 0.19 |

![Scoring candidates, choosing one and feeding it back](/assets/img/graphics/post_19/gray/next_token_dark.webp){: .dark }
![Scoring candidates, choosing one and feeding it back](/assets/img/graphics/post_19/gray/next_token_light.webp){: .light }

In the figure, the model gives a score to *mat*, *sofa* and *moon*, picks *mat* and adds it to the text for the next round.

Low temperature concentrates probability; high temperature spreads it. Generation selects the highest-probability token or samples from the distribution, appends it, and repeats.

### How the numbers are learned

Embedding tables and projection weights start from random initialization. Keys and values are activations computed from them. Training predicts targets hidden by the task's input construction, measures error, and updates parameters.

The standard loss is **cross-entropy**, inherited from probabilistic classification:

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{n}\sum_{i=1}^{n}\log p_i
$$

where $n$ is the number of tokens to guess and $p_i$ the probability the model gave to the right one. A confident correct guess costs little, a bad one costs a lot.

**Example:** giving *mat* a probability of 0.67 costs 0.40. Giving it 0.09 costs 2.41.

![The training cycle](/assets/img/graphics/post_19/gray/training_loop_dark.webp){: .dark }
![The training cycle](/assets/img/graphics/post_19/gray/training_loop_light.webp){: .light }

In the figure, one bad guess on *mat* costs 2.41, the weights are nudged, and after many rounds the same guess costs 0.40.

Models are often compared with **perplexity**, $\mathrm{PPL}=\exp(\mathcal{L}_{\mathrm{CE}})$. A perplexity of 10 means the model hesitates as much as if it had to choose between 10 equally likely words.

Backpropagation computes gradients. Basic **gradient descent** updates:

$$
\theta \leftarrow \theta-\eta\nabla_\theta\mathcal{L}
$$

where $\theta$ is any number of the model, $\nabla_\theta\mathcal{L}$ (the **gradient**) says how the loss changes when that number grows, and $\eta$ is the size of the step.

**Example:** a weight equal to 0.50 with a gradient of 2 and a step of 0.1 becomes $0.50 - 0.1 \times 2 = 0.30$.

Words occurring in similar contexts receive related training signals. Their representations acquire useful structure without explicit rules declaring which words are alike.

### Fluent is not true

Guessing words one after another gives the probability of a whole sentence by the chain rule:

$$
P(w_1,\ldots,w_n)=\prod_{i=1}^{n}P(w_i\mid w_1,\ldots,w_{i-1})
$$

Training increases this likelihood on observed text, and nothing in it tests whether a sentence is true. A **hallucination** is false content presented as fact: frequent claims can be probable even when wrong.

So the model can now write fluently about passwords, but it has never read **your** help page, and nothing stops it from inventing one.

---

## 4. Finding the Right Page

Before the model answers, we have to find the right passage: cut the page into pieces, turn each piece and the question into one vector, and compare them.

### Cut the page into chunks

Say the help page covers billing, password reset and opening hours. A document covering several topics makes a poor single embedding. **Chunking** divides it into separately searchable passages, trading retrieval precision against retained context.

Each strategy is a short function:

```python
import re

# fixed size:            "abcdefgh", 3  -> ["abc", "def", "gh"]
def by_size(t, n): return [t[i:i+n] for i in range(0, len(t), n)]

# size with overlap:     "abcdefg", 4, 1 -> ["abcd", "defg"]
def by_overlap(t, n, o):
    assert 0 <= o < n
    return [t[i:i+n] for i in range(0, max(len(t) - o, 1), n - o)] if t else []

# sentence:              "Hi. Bye."     -> ["Hi.", "Bye."]
def by_sentence(t): return re.split(r"(?<=[.!?])\s+", t.strip())

# paragraph:             "A\n\nB"       -> ["A", "B"]
def by_paragraph(t): return t.split("\n\n")

# recursive: large cuts first, smaller ones only where a piece is still too long
def recursive(t, n):
    if len(t) <= n:
        return [t]
    for split in (by_paragraph, by_sentence):
        parts = split(t)
        if len(parts) > 1:
            return [c for p in parts if p.strip() for c in recursive(p, n)]
    return by_size(t, n)
```

Here $0\le o<n$ is overlap. Character-based limits are simple to implement, but the model's actual limit is measured in tokens. Sentence splitting based only on punctuation also needs care around abbreviations.

Small chunks isolate a topic but can lose definitions or qualifications. Large chunks preserve context while mixing subjects into one vector. Store document identity and location alongside each chunk so retrieved passages remain attributable.

Each chunk is a short text, but the model so far gives one vector per **token**.

### One vector per text

A model returns a table $H$ with one row per token. Search needs a single vector per text. **Pooling** merges the rows, and **normalization** gives the result a length of 1.

Masked mean pooling is:

$$
u=\frac{\sum_{i=1}^{T}m_iH_{i,:}}{\sum_{i=1}^{T}m_i},
\qquad e=\frac{u}{\lVert u\rVert_2}
$$

$m_i$ is 1 for a real token and 0 for padding (empty slots added so that texts have the same length). So $u$ is the average of the real token vectors, and $e$ is $u$ divided by its length.

**Example:** two tokens $(1, 3)$ and $(3, 1)$ average to $(2, 2)$. Its length is 2.83, so $e = (0.71, 0.71)$.

Other choices use the `[CLS]` output or a featurewise maximum. Pooling itself does not guarantee semantic geometry; the training objective matters.

**Sentence-BERT** adapted BERT with shared encoders and sentence-pair training so that sentences could be encoded independently. This solved the cost of running BERT jointly on every candidate pair.

In code, pooling and similarity take a few lines:

```python
import numpy as np

H = np.array([[1.0, 3.0], [3.0, 1.0]])   # token vectors, shape (T, d)
e = H.mean(axis=0)                       # mean pooling
e /= np.linalg.norm(e)                   # unit length
score = float(np.array([1.0, 0.0]) @ e)  # cosine with a unit query
```

Its pooling comparison measured agreement with human sentence-pair ratings, with higher scores better:

| Pooling after rated-pair training | Mean | Max | CLS |
| --- | --- | --- | --- |
| Score | **87.44** | 69.92 | 86.62 |

Plain averaged BERT vectors scored **54.81**, below averaged **GloVe** vectors at **61.32**. Those results belong to the reported evaluation setup, rather than establishing one universal pooling ranking.

For finding the closest pair among 10,000 sentences, the paper reports about **65 hours** with pairwise BERT on a V100 GPU, versus about **5 seconds** using sentence embeddings.

Retrieval compares the question vector with stored document vectors. A slower **cross-encoder** can then rerank candidates by reading each question-document pair together. Independent encoding makes the first pass cheap; joint encoding provides richer interaction for the shortlist.

A model trained to guess words has no reason to put a question next to its answer. That has to be trained for.

### Teaching questions to find answers

Token prediction does not directly require equivalent meanings to occupy nearby points. **Contrastive learning** adds that requirement by distinguishing a matching document from competing candidates.

**InfoNCE**, introduced in contrastive predictive coding, expresses this as classification among candidates:

$$
\mathcal{L}_{\mathrm{NCE}}
=-\log\frac{\exp(s(q,d^+)/\tau)}
{\sum_{j=1}^{N}\exp(s(q,d_j)/\tau)}
$$

where $q$ is the question vector, $d_j$ the candidate documents, $d^+$ the right one and $s$ a similarity score. The fraction is the share of the right document, exactly the softmax of section 2.

**Example:** with two candidates, if the right one scores 2 and the other 0, the share is 0.88 and the loss is 0.13. If the scores are swapped, the share is 0.12 and the loss jumps to 2.13. Training pushes toward the first case. The wrong candidates usually come from the same batch, and if one of them is in fact correct, the model learns the wrong lesson.

The encoder need not originate from BERT. **LLM2Vec** adapts a decoder-only model by removing causal attention, continuing training with masked next-token prediction, then applying contrastive learning. The point is to change both accessible context and the objective shaping the final vectors.

What remains is to say what *close* means, and how much to trust it.

### How close is close

For two vectors $a$ and $b$:

$$
\cos(a,b)=\frac{a^\top b}{\lVert a\rVert_2\lVert b\rVert_2},
\qquad
\lVert a-b\rVert_2^2=2-2\cos(a,b)
\quad\text{if }\lVert a\rVert_2=\lVert b\rVert_2=1
$$

The cosine looks at the angle between two arrows and ignores their length: 1 means same direction, 0 means unrelated directions.

**Example:** $a=(1,0)$ and $b=(0.8, 0.6)$ both have length 1. Their cosine is 0.8, and their squared distance is $2 - 2 \times 0.8 = 0.4$. A higher cosine always means a smaller distance here, so both give the same ranking.

**High dimensions.** Independent uniformly random unit vectors in $n$ dimensions have cosine centered at zero, with standard deviation $1/\sqrt{n}$. At $n=768$, that is about **0.036**. Near-orthogonality is the random baseline; learned embeddings need not follow it.

**Limits of cosine.** A 2024 study of a simpler model family shows that some training setups permit coordinate rescaling that preserves predictions while changing cosine. Similarity depends on the learned representation and objective, rather than being an intrinsic property of text.

> Close does not mean correct. In a small test with `all-MiniLM-L6-v2`, *"The patient has a fever."* scored 0.86 with *"The patient does not have a fever."*, and only 0.64 with *"The sick person is running a high temperature."*.
{: .prompt-warning }

---

## 5. Answering at a Reasonable Cost

### Retrieve, then answer

We have the pieces to find the right passage. The model's parameters do not contain your help page, but its prompt can supply it, within the **context window**.

**RAG**, or retrieval-augmented generation, combines a document index with a generator. Encode chunks once, then retrieve for each question:

$$
I_k=\operatorname{TopK}_{i}\; s(q,e_i)
$$

In words: turn the question into a vector $q$, compare it with the vector $e_i$ of every chunk, and keep the $k$ best. The model then answers with those chunks in front of it.

Retrieval makes large, changing collections accessible without placing everything in the prompt. Its failure mode is missing evidence: the generator cannot use a passage retrieval never supplies.

Retrieval is worth measuring on its own, before looking at any generated answer. The usual metric is **recall at k**, inherited from information retrieval:

$$
\mathrm{Recall@}k=\frac{\text{needed chunks that were found}}{\text{needed chunks}}
$$

**Example:** if 4 chunks are needed to answer and 3 of them are among the retrieved ones, recall is 0.75. If this number is low, a better generator will not help.

The model now has to read the retrieved text and write an answer, and reading costs memory.

### Where the memory goes

Answering means holding the model, and everything it is reading, in memory. GPUs use fast, limited **VRAM**. Its capacity constrains model size, context length and concurrent requests.

#### The weights

An 8-billion-parameter model stored at 16 bits uses 2 bytes per parameter, about **14.9 GiB**: $8 \text{ billion} \times 2 = 16$ billion bytes, and one GiB is $2^{30}$ bytes. Its weights fit on a **24 GiB** card but exceed **12 GiB**.

At 8 bits, raw weight storage falls to about **7.5 GiB**. This is **quantization**: fewer bits trade numerical precision for capacity. Runtime buffers and quantization metadata add overhead beyond raw parameter storage.

#### One token at a time

Generation has two phases: **prefill** processes the prompt in parallel; **decode** produces subsequent tokens sequentially.

At each decode step, the new query attends to earlier keys and values. Under causal attention, later tokens cannot change those earlier representations. Recomputing them would repeat token-position work:

$$
\sum_{t=1}^{T}t=\frac{T(T+1)}{2}
$$

where $T$ is the number of tokens. **Example:** writing 4 tokens without memory means computing $1+2+3+4=10$ times, when only 4 results are different.

For $T=8192$, this is about **33.6 million** token-position evaluations for only **8,192** distinct key/value results per layer. This count describes repeated projection work, rather than all attention arithmetic. The **KV cache** stores those results once; attention still reads the growing history.

![The cache grows by one column per step](/assets/img/graphics/post_19/gray/kv_cache_dark.webp){: .dark }
![The cache grows by one column per step](/assets/img/graphics/post_19/gray/kv_cache_light.webp){: .light }

In the figure, each step computes the key and value of one new token (highlighted) and reuses the earlier ones.

#### What the cache costs

For a batch of equally long sequences:

$$
B_{\mathrm{KV}}=2BLH_{\mathrm{KV}}d_hTb
$$

where $B$ is the number of conversations, $L$ the number of layers, $H_{\mathrm{KV}}$ the number of key/value heads, $d_h$ the size of a head, $T$ the number of tokens, $b$ the bytes per number, and 2 counts the key and the value.

**Example:** with $L=32$, $H_{\mathrm{KV}}=32$, $d_h=128$ and $b=2$, one token costs half a megabyte: $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes. A conversation of 8,192 tokens costs exactly **4 GiB**.

The 24 GiB card has about **9.1 GiB** left after weights. Two such conversations consume 8 GiB, leaving about **1.1 GiB** for everything else. Loading successfully therefore says little about available serving capacity.

![Weights and two caches sharing one GPU](/assets/img/graphics/post_19/gray/vram_budget_dark.webp){: .dark }
![Weights and two caches sharing one GPU](/assets/img/graphics/post_19/gray/vram_budget_light.webp){: .light }

In the figure, the weights and two long chats already fill the card, with 1.1 GiB left.

#### Making it smaller

With **grouped-query attention** (GQA), several query heads share one pair of keys and values. With 32 query heads sharing 8 key/value heads, the example's **4 GiB** drop to **1 GiB**.

#### Reusing it between requests

A thousand requests with identical initial instructions otherwise repeat the same prefill work. **Prefix caching** retains those activations across requests. Reuse requires an identical token prefix and compatible model execution.

**Semantic caching** instead stores complete answers and returns them for similar questions. It avoids generation, but similarity can hide a changed condition and return an answer to a different question.

### Read everything once

If the whole help center is small, a cache can replace the search.

**CAG**, or cache-augmented generation, applies prefix caching to documents. Process the collection once and reuse its KV cache for subsequent questions. Documents must fit the context window; the cache occupies memory, and each new token still attends to it.

At the example's storage rate, **128,000 tokens** need about **62 GiB**. CAG therefore suits small, stable collections.

![Retrieval at question time against a prepared cache](/assets/img/graphics/post_19/gray/rag_vs_cag_dark.webp){: .dark }
![Retrieval at question time against a prepared cache](/assets/img/graphics/post_19/gray/rag_vs_cag_light.webp){: .light }

In the figure, RAG scores three chunks and sends only *password reset* to the model. CAG has read all three beforehand and only adds the question.

---

## References

- [Transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning)), [BERT](https://en.wikipedia.org/wiki/BERT_(language_model))
- [Hallucination](https://en.wikipedia.org/wiki/Hallucination_(artificial_intelligence))
- [Sentence-BERT](https://arxiv.org/abs/1908.10084), [InfoNCE](https://arxiv.org/abs/1807.03748), [LLM2Vec](https://arxiv.org/abs/2404.05961)
- [Is cosine similarity really about similarity?](https://arxiv.org/abs/2403.05440)
- [RAG](https://arxiv.org/abs/2005.11401), [Cache-Augmented Generation](https://arxiv.org/abs/2412.05481)
