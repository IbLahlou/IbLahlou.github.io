---
title: "Clustering: What Does It Mean to Belong?"
description: Five ideas of a cluster, the silhouette score, and HDBSCAN, kept short
date: 2026-12-26
categories:
  - Machine Learning
  - Data Science
tags:
  - clustering
  - hdbscan
  - silhouette
  - unsupervised-learning
math: true
mermaid: true
---

## Overview

Clustering groups points **without labels**. The aim is to summarize: instead of reading 10,000 rows, you study a few groups, and notice what fits nowhere.

So the real question is not "which algorithm?" but **"why does this point belong here?"** There is no single answer. Kleinberg (2002) even showed that no clustering function can satisfy three very reasonable rules at once.

---

## 1. Five Ideas of a Cluster

| Idea | A point belongs because... | Example | Struggles when |
|---|---|---|---|
| **Centroid** | it is closest to this center | K-means | shapes are not round |
| **Connectivity** | it is linked to a near neighbor | Hierarchical | noise builds bridges |
| **Distribution** | this law probably generated it | Gaussian mixture | the law is wrong |
| **Density** | it lives in a crowded area | DBSCAN, HDBSCAN | dimensions are many |
| **Graph** | it shares more edges inside than outside | Spectral, Louvain | the graph is badly built |

Belonging also comes in three strengths:

- **Hard**: one point, one cluster (K-means)
- **Soft**: a degree of membership (Gaussian mixture)
- **None**: the point is noise (DBSCAN, HDBSCAN)

The last one matters. Being allowed to say "this belongs nowhere" is often more honest than forcing a group.

---

## 2. Silhouette: Is the Point at Home?

Peter Rousseeuw proposed the silhouette in 1987. For each point, take $a$, the mean distance to its own cluster, and $b$, the mean distance to the nearest other cluster:

$$s = \frac{b - a}{\max(a, b)}$$

| Value | Reading |
|---|---|
| near $1$ | well inside its cluster |
| near $0$ | on the border |
| below $0$ | probably in the wrong cluster |

The score of a clustering is the average over all points. It needs no labels, but it has a taste: **it likes compact, round groups**.

---

## 3. HDBSCAN: Crowds at Every Scale

DBSCAN (1996) asks you for one distance threshold, so it struggles when some crowds are tight and others loose. HDBSCAN (Campello, Moulavi and Sander, 2013) tries all thresholds and keeps the groups that **last**.

```mermaid
flowchart LR
    A[Stretch sparse areas] --> B[Minimum spanning tree]
    B --> C[Hierarchy]
    C --> D[Drop tiny branches]
    D --> E[Keep stable clusters]
```

The stretching uses the **mutual reachability distance**:

$$d_{mreach}(a, b) = \max\left(core_k(a),\; core_k(b),\; d(a, b)\right)$$

where $core_k(a)$ is the distance from $a$ to its $k$-th nearest neighbor. Lonely points get pushed away from everyone.

```python
from sklearn.cluster import HDBSCAN

model = HDBSCAN(min_cluster_size=15).fit(X)
model.labels_         # -1 means noise
model.probabilities_  # strength of membership in its own cluster
```

You do not choose the number of clusters. You choose the smallest group you care about.

---

## 4. When the Score Disagrees

Two interleaved half-moons, 500 points, a little noise (`make_moons`, `noise=0.06`, `random_state=42`):

![K-means and HDBSCAN on two moons](/assets/img/graphics/post_18/dark/moons.webp){: .dark }
![K-means and HDBSCAN on two moons](/assets/img/graphics/post_18/light/moons.webp){: .light }
_Figure 1.0: The same data, two ideas of belonging_

| Method | Silhouette | Agreement with true moons (ARI) |
|---|---|---|
| K-means | 0.49 | 0.26 |
| HDBSCAN | 0.33 | 1.00 |

HDBSCAN marked no point as noise here, so both scores cover all 500 points.

HDBSCAN recovers the two moons exactly, yet silhouette prefers K-means. The score measures roundness, not truth.

For density clusters, look at **DBCV** (Moulavi et al., 2014) instead. If you still use silhouette, remove the noise points first and report how many you removed.

---

## Takeaway

- Decide what "belonging" means for your problem, **then** pick the algorithm
- Round groups, known count: K-means
- Odd shapes, uneven density, outliers: HDBSCAN
- A score is an opinion. Plot the data and read a few points from each cluster

---

## References

- [An Impossibility Theorem for Clustering](https://papers.nips.cc/paper/2340-an-impossibility-theorem-for-clustering)
- [How HDBSCAN Works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html)
- [Accelerated Hierarchical Density Clustering](https://arxiv.org/abs/1705.07321)
- [Internal Evaluation of Density-Based Clusterings with Noise](https://arxiv.org/abs/2503.00127): limits of silhouette and DBCV
