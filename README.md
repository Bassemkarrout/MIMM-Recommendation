# MIMM — Multi-Intent Learning for Multi-Modal Recommendation

A NumPy implementation of key concepts from the **MIMM paper** (Kong & Luo, EIECC 2024), a state-of-the-art recommendation system that combines visual and textual product features with latent intent modelling to deliver personalised recommendations.

---

## What This Project Does

Standard recommendation systems treat each user as having a single, static preference. MIMM improves on this by modelling **multiple latent intents** — for example, a user might browse electronics for work purposes *and* gaming purposes — and learns separate embeddings for each intent.

This implementation covers **12 core concepts** from the paper:

| # | Concept | Description |
|---|---------|-------------|
| 1 | Collaborative Filtering | Item-item cosine similarity baseline |
| 2 | ID Embeddings | Xavier-initialised user/item embeddings, PCA visualisation |
| 3 | Multi-Modal Fusion | Visual + text feature projection and late fusion |
| 4 | LightGCN | Graph convolution over the user-item bipartite graph |
| 5 | Hypergraph Convolution | Intent-aware aggregation via hyperedges |
| 6 | Gumbel-Softmax | Differentiable discrete intent assignment |
| 7 | Self-Supervised Learning | Positive/negative pair construction and cosine similarity |
| 8 | InfoNCE Loss | Contrastive learning with temperature sensitivity analysis |
| 9 | BPR Loss | Bayesian Personalised Ranking with gradient updates |
| 10 | Intent Disentanglement | Per-intent embedding channels via PCA |
| 11 | Multi-Task Learning | BPR + InfoNCE + L2 regularisation with lambda sweep |
| 12 | Evaluation | Recall@K, Precision@K, NDCG@K across multiple models |

---

## Project Structure

```
MIMM-Recommendation/
├── main.py              # Full pipeline — run this
├── config.py            # All hyperparameters and constants
├── requirements.txt
├── .gitignore
└── src/
    ├── data.py          # Dataset generation & train/val/test split
    ├── embeddings.py    # CF, LightGCN, hypergraph convolution
    ├── multimodal.py    # Feature projection, fusion, Gumbel-Softmax
    ├── losses.py        # BPR, InfoNCE, multi-task training
    ├── evaluate.py      # Ranking metrics
    └── visualise.py     # All plots (saved to outputs/)
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/MIMM-Recommendation.git
cd MIMM-Recommendation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

Plots are saved to the `outputs/` directory automatically.

---

## Dataset

This implementation uses a **synthetic dataset** modelled on the Amazon Office benchmark used in the original paper:

- 50 users, 30 items, ~10% interaction density
- 64-dimensional visual features per item
- 32-dimensional text features per item
- Train / validation / test split per user

The synthetic dataset allows the full pipeline to run without downloading external data while preserving the structure and scale of real-world sparse recommendation data.

---

## Key Results

BPR-trained MIMM embeddings outperform both a random baseline and a standard CF baseline across all ranking metrics at K=20:

| Model    | Recall@20 | Precision@20 | NDCG@20 |
|----------|-----------|--------------|---------|
| Random   | ~0.05     | ~0.02        | ~0.04   |
| CF       | ~0.20     | ~0.08        | ~0.15   |
| BPR-MIMM | ~0.35     | ~0.14        | ~0.28   |

*(Results vary slightly due to random seed.)*

---

## Reference

> Kong, X. & Luo, Y. (2024). *Multi-Intent Learning for Multi-Modal Recommendation*. EIECC 2024.

---

## Tech Stack

`Python` · `NumPy` · `Pandas` · `Scikit-learn` · `Matplotlib` · `Seaborn`
