"""
losses.py
---------
Loss functions and training routines:
  - BPR (Bayesian Personalised Ranking) loss + gradient update
  - InfoNCE contrastive loss
  - Self-supervised augmentation
  - Multi-task training combining BPR + InfoNCE + L2 regularisation
"""

import numpy as np


# ── Augmentation ─────────────────────────────────────────────────────────────

def augment_embeddings(embeddings, dropout=0.2, noise_scale=0.01):
    """
    Create an augmented view of embeddings via dropout and Gaussian noise.

    Parameters
    ----------
    embeddings  : (n, d) embedding matrix
    dropout     : fraction of dimensions randomly zeroed
    noise_scale : std of additive Gaussian noise

    Returns
    -------
    augmented : (n, d) perturbed embeddings
    """
    dropout_mask = (np.random.rand(*embeddings.shape) > dropout).astype(float)
    return embeddings * dropout_mask + np.random.randn(*embeddings.shape) * noise_scale


# ── InfoNCE Loss ──────────────────────────────────────────────────────────────

def infonce_loss(Z1, Z2, temperature=0.2):
    """
    InfoNCE contrastive loss between two sets of embeddings.
    Diagonal entries are treated as positive pairs.

    Parameters
    ----------
    Z1, Z2      : (n, d) normalised embedding matrices
    temperature : softmax temperature (lower = sharper contrast)

    Returns
    -------
    loss : scalar float
    """
    n = Z1.shape[0]
    z1 = Z1 / (np.linalg.norm(Z1, axis=1, keepdims=True) + 1e-8)
    z2 = Z2 / (np.linalg.norm(Z2, axis=1, keepdims=True) + 1e-8)

    logits = (z1 @ z2.T) / temperature
    logits -= logits.max(axis=1, keepdims=True)                   # numerical stability
    log_softmax = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True) + 1e-8)
    return float(-log_softmax[np.arange(n), np.arange(n)].mean())


# ── BPR Loss & Training ───────────────────────────────────────────────────────

def bpr_loss(user_embeddings, item_embeddings, positive_indices, negative_indices):
    """
    Bayesian Personalised Ranking loss for a batch of (user, pos, neg) triples.

    Parameters
    ----------
    user_embeddings  : (batch, d) user embedding rows
    item_embeddings  : (NUM_ITEMS, d) all item embeddings
    positive_indices : (batch,) indices of positive items
    negative_indices : (batch,) indices of negative items

    Returns
    -------
    loss : scalar float
    """
    pos_scores = (user_embeddings * item_embeddings[positive_indices]).sum(axis=1)
    neg_scores = (user_embeddings * item_embeddings[negative_indices]).sum(axis=1)
    diff = pos_scores - neg_scores
    return float(-np.log(1 / (1 + np.exp(-diff.clip(-30, 30))) + 1e-8).mean())


def sample_bpr_triples(R, batch_size=128):
    """
    Sample a batch of (user, positive_item, negative_item) triples.

    Parameters
    ----------
    R          : (NUM_USERS, NUM_ITEMS) interaction matrix
    batch_size : number of triples to sample

    Returns
    -------
    users, positives, negatives : three integer arrays of length ≤ batch_size
    """
    users, positives, negatives = [], [], []
    for _ in range(batch_size):
        u = np.random.randint(R.shape[0])
        pos_items = np.where(R[u] == 1)[0]
        neg_items = np.where(R[u] == 0)[0]
        if len(pos_items) == 0 or len(neg_items) == 0:
            continue
        users.append(u)
        positives.append(np.random.choice(pos_items))
        negatives.append(np.random.choice(neg_items))
    return np.array(users), np.array(positives), np.array(negatives)


def train_bpr(R, user_embeddings, item_embeddings,
              epochs=60, lr=0.005, l2_lambda=0.001, batch_size=128):
    """
    Train user and item embeddings using BPR loss with gradient updates.

    Parameters
    ----------
    R               : interaction matrix
    user_embeddings : initial (NUM_USERS, d) embeddings — modified in-place
    item_embeddings : initial (NUM_ITEMS, d) embeddings — modified in-place
    epochs          : training epochs
    lr              : learning rate
    l2_lambda       : L2 regularisation coefficient
    batch_size      : triples per epoch

    Returns
    -------
    loss_curve : list of per-epoch BPR loss values
    """
    Eu = user_embeddings.copy()
    Ei = item_embeddings.copy()
    loss_curve = []

    for _ in range(epochs):
        users, pos_items, neg_items = sample_bpr_triples(R, batch_size)
        if len(users) == 0:
            loss_curve.append(loss_curve[-1] if loss_curve else 1.0)
            continue

        loss_curve.append(bpr_loss(Eu[users], Ei, pos_items, neg_items))

        for u, p, n in zip(users, pos_items, neg_items):
            pos_score = Eu[u] @ Ei[p]
            neg_score = Eu[u] @ Ei[n]
            sigmoid   = 1 / (1 + np.exp(pos_score - neg_score))

            Eu[u]  += lr * sigmoid * (Ei[p] - Ei[n]) - l2_lambda * Eu[u]
            Ei[p]  += lr * sigmoid * Eu[u]            - l2_lambda * Ei[p]
            Ei[n]  -= lr * sigmoid * Eu[u]            - l2_lambda * Ei[n]

    return Eu, Ei, loss_curve


def train_multitask(R, epochs=25, lr=0.005, l2_lambda=0.001,
                    cl_lambda=0.01, temperature=0.2, batch_size=64):
    """
    Multi-task training: BPR ranking loss + InfoNCE contrastive loss + L2 regularisation.

    Parameters
    ----------
    R           : interaction matrix
    epochs      : training epochs
    lr          : learning rate
    l2_lambda   : weight for L2 penalty
    cl_lambda   : weight for contrastive loss term
    temperature : InfoNCE temperature
    batch_size  : triples per epoch

    Returns
    -------
    curves : dict with keys 'bpr', 'cl', 'total' — each a list of per-epoch losses
    """
    n_users, n_items = R.shape
    Eu = (np.random.randn(n_users, 16) * 0.1).astype(np.float32)
    Ei = (np.random.randn(n_items, 16) * 0.1).astype(np.float32)
    curves = {"bpr": [], "cl": [], "total": []}

    for _ in range(epochs):
        users, pos_items, neg_items = sample_bpr_triples(R, batch_size)
        if len(users) == 0:
            continue

        bpr  = bpr_loss(Eu[users], Ei, pos_items, neg_items)
        v1   = augment_embeddings(Eu)
        v2   = augment_embeddings(Eu + 0.01 * np.random.randn(*Eu.shape))
        cl   = infonce_loss(v1, v2, temperature)
        l2   = float(np.sum(Eu ** 2) + np.sum(Ei ** 2))
        total = bpr + cl_lambda * cl + l2_lambda * l2

        curves["bpr"].append(bpr)
        curves["cl"].append(cl)
        curves["total"].append(total)

    return curves
