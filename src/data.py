"""
data.py
-------
Synthetic dataset generation and train/val/test splitting,
modelled on the Amazon Office benchmark used in the MIMM paper.
"""

import numpy as np
from config import (
    NUM_USERS, NUM_ITEMS, VISUAL_DIM, TEXT_DIM,
    EMBED_DIM, RANDOM_SEED
)


def generate_dataset():
    """
    Generate a synthetic user-item interaction matrix and
    random visual / text feature matrices for each item.

    Returns
    -------
    R              : (NUM_USERS, NUM_ITEMS) binary interaction matrix
    visual_features: (NUM_ITEMS, VISUAL_DIM) float32 array
    text_features  : (NUM_ITEMS, TEXT_DIM)   float32 array
    user_embeddings: (NUM_USERS, EMBED_DIM)  Xavier-initialised float32
    item_embeddings: (NUM_ITEMS, EMBED_DIM)  Xavier-initialised float32
    """
    np.random.seed(RANDOM_SEED)

    # Sparse interaction matrix (~10 % density)
    R = (np.random.rand(NUM_USERS, NUM_ITEMS) < 0.10).astype(float)

    # Guarantee every user and item has at least one interaction
    for u in range(NUM_USERS):
        if R[u].sum() == 0:
            R[u, np.random.randint(NUM_ITEMS)] = 1.0
    for i in range(NUM_ITEMS):
        if R[:, i].sum() == 0:
            R[np.random.randint(NUM_USERS), i] = 1.0

    visual_features = np.random.randn(NUM_ITEMS, VISUAL_DIM).astype(np.float32)
    text_features   = np.random.randn(NUM_ITEMS, TEXT_DIM).astype(np.float32)

    # Xavier initialisation for ID embeddings
    xavier_scale     = np.sqrt(2.0 / (NUM_USERS + EMBED_DIM))
    user_embeddings  = (np.random.randn(NUM_USERS, EMBED_DIM) * xavier_scale).astype(np.float32)
    item_embeddings  = (np.random.randn(NUM_ITEMS, EMBED_DIM) * xavier_scale).astype(np.float32)

    return R, visual_features, text_features, user_embeddings, item_embeddings


def split_interactions(R, test_ratio=0.1, val_ratio=0.1):
    """
    Split each user's positive interactions into train / val / test sets.

    Parameters
    ----------
    R          : binary interaction matrix (NUM_USERS, NUM_ITEMS)
    test_ratio : fraction of interactions held out for testing
    val_ratio  : fraction of interactions held out for validation

    Returns
    -------
    R_train, R_val, R_test : three binary matrices of the same shape as R
    """
    R_train = np.zeros_like(R)
    R_val   = np.zeros_like(R)
    R_test  = np.zeros_like(R)

    for u in range(R.shape[0]):
        positive_items = np.where(R[u] == 1)[0]

        # Users with fewer than 3 interactions go entirely to train
        if len(positive_items) < 3:
            R_train[u, positive_items] = 1
            continue

        np.random.shuffle(positive_items)
        n_test = max(1, int(len(positive_items) * test_ratio))
        n_val  = max(1, int(len(positive_items) * val_ratio))

        R_test [u, positive_items[:n_test]]                  = 1
        R_val  [u, positive_items[n_test : n_test + n_val]]  = 1
        R_train[u, positive_items[n_test + n_val:]]          = 1

    return R_train, R_val, R_test
