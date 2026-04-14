"""
embeddings.py
-------------
Graph-based embedding methods:
  - Collaborative filtering (item-item cosine similarity)
  - LightGCN propagation over the user-item bipartite graph
  - Hypergraph convolution for intent-aware aggregation
"""

import numpy as np
from config import NUM_USERS, NUM_INTENTS, EMBED_DIM


# ── Collaborative Filtering ───────────────────────────────────────────────────

def cosine_similarity_matrix(matrix):
    """
    Compute a row-wise cosine similarity matrix.

    Parameters
    ----------
    matrix : (n, d) array

    Returns
    -------
    sim : (n, n) similarity matrix
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    normalised = matrix / norms
    return normalised @ normalised.T


def cf_recommend(user_id, R, item_similarity, top_k=5):
    """
    Item-based collaborative filtering recommendation.

    Parameters
    ----------
    user_id         : target user index
    R               : (NUM_USERS, NUM_ITEMS) interaction matrix
    item_similarity : (NUM_ITEMS, NUM_ITEMS) cosine similarity matrix
    top_k           : number of items to recommend

    Returns
    -------
    top_items  : indices of top-k recommended items
    top_scores : corresponding recommendation scores
    """
    scores = item_similarity @ R[user_id]
    scores[R[user_id] == 1] = -1           # mask already-seen items
    top_items = np.argsort(scores)[::-1][:top_k]
    return top_items, scores[top_items]


# ── LightGCN ──────────────────────────────────────────────────────────────────

def build_bipartite_adjacency(R):
    """
    Build the full bipartite adjacency matrix A from interaction matrix R.

    A = [[0,   R  ],
         [R^T, 0  ]]

    Parameters
    ----------
    R : (NUM_USERS, NUM_ITEMS) interaction matrix

    Returns
    -------
    A : (NUM_USERS+NUM_ITEMS, NUM_USERS+NUM_ITEMS) adjacency matrix
    """
    n_users, n_items = R.shape
    top    = np.hstack([np.zeros((n_users, n_users)), R])
    bottom = np.hstack([R.T, np.zeros((n_items, n_items))])
    return np.vstack([top, bottom])


def symmetric_normalise(A):
    """
    Symmetrically normalise an adjacency matrix: D^{-1/2} A D^{-1/2}.

    Parameters
    ----------
    A : square adjacency matrix

    Returns
    -------
    A_norm : normalised adjacency matrix
    """
    degree = A.sum(axis=1)
    degree[degree == 0] = 1e-8
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    return D_inv_sqrt @ A @ D_inv_sqrt


def lightgcn_propagate(initial_embeddings, A_norm, num_layers=2):
    """
    LightGCN: propagate embeddings over the graph and average across layers.

    Parameters
    ----------
    initial_embeddings : (NUM_USERS+NUM_ITEMS, EMBED_DIM)
    A_norm             : symmetrically normalised adjacency matrix
    num_layers         : number of propagation layers

    Returns
    -------
    final_embeddings : layer-averaged embeddings, same shape as input
    """
    E = initial_embeddings.copy()
    layer_outputs = [E.copy()]
    for _ in range(num_layers):
        E = A_norm @ E
        layer_outputs.append(E.copy())
    return np.mean(layer_outputs, axis=0)


# ── Hypergraph Convolution ────────────────────────────────────────────────────

def init_intent_matrix(embed_dim, num_intents):
    """
    Initialise a normalised intent projection matrix C of shape (embed_dim, num_intents).
    Each column is a unit vector representing one intent direction.
    """
    raw = np.random.randn(embed_dim, num_intents).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=0, keepdims=True)


def hypergraph_convolution(embeddings, intent_matrix, dropout=0.1):
    """
    Hypergraph convolution: project embeddings onto intent space then back.

    Parameters
    ----------
    embeddings    : (n, embed_dim)
    intent_matrix : (embed_dim, num_intents)  — columns are intent directions
    dropout       : fraction of intent activations to zero out

    Returns
    -------
    aggregated : (n, embed_dim) intent-aggregated embeddings
    """
    # Project to intent space
    intent_activations = embeddings @ intent_matrix          # (n, K)
    dropout_mask = (np.random.rand(*intent_activations.shape) > dropout).astype(float)
    intent_activations_dropped = intent_activations * dropout_mask

    # Project back to embedding space
    aggregated = intent_activations_dropped @ intent_matrix.T / (intent_activations.shape[1] + 1e-8)
    return aggregated


def disentangle_by_intent(embeddings, num_intents):
    """
    Split embedding dimensions evenly across intents (intent disentanglement).

    Parameters
    ----------
    embeddings  : (n, embed_dim)
    num_intents : number of intent channels K

    Returns
    -------
    channels : list of K arrays, each (n, embed_dim) with only intent-k dims active
    """
    embed_dim = embeddings.shape[1]
    chunk_size = embed_dim // num_intents
    channels = []
    for k in range(num_intents):
        start = k * chunk_size
        end   = start + chunk_size if k < num_intents - 1 else embed_dim
        channel = np.zeros_like(embeddings)
        channel[:, start:end] = embeddings[:, start:end]
        channels.append(channel)
    return channels
