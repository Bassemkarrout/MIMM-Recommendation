"""
multimodal.py
-------------
Multi-modal feature extraction and fusion:
  - Linear projection of visual and text features into embedding space
  - User-side modal embedding aggregation
  - Late fusion (average) of visual and text modalities
  - Gumbel-Softmax for differentiable discrete intent assignment
"""

import numpy as np


def linear_projection(features, input_dim, output_dim, seed=0, dropout=0.1):
    """
    Project feature matrix into a lower-dimensional embedding space
    using a Xavier-initialised linear layer followed by ReLU and dropout.

    Parameters
    ----------
    features   : (n, input_dim) input feature matrix
    input_dim  : dimensionality of input features
    output_dim : target embedding dimensionality
    seed       : random seed for reproducibility
    dropout    : dropout rate applied after ReLU

    Returns
    -------
    projected : (n, output_dim) projected embeddings
    """
    np.random.seed(seed)
    W = (np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / (input_dim + output_dim))).astype(np.float32)
    activated = np.maximum(0, features @ W)                               # ReLU
    dropout_mask = (np.random.rand(*activated.shape) > dropout).astype(np.float32)
    return activated * dropout_mask


def aggregate_user_modal_embeddings(R, item_modal_embeddings):
    """
    Compute user-side modal embeddings by averaging interacted items' embeddings.

    Parameters
    ----------
    R                    : (NUM_USERS, NUM_ITEMS) binary interaction matrix
    item_modal_embeddings: (NUM_ITEMS, EMBED_DIM) projected item embeddings

    Returns
    -------
    user_modal_embeddings: (NUM_USERS, EMBED_DIM)
    """
    interaction_counts = R.sum(axis=1, keepdims=True).clip(min=1)
    return (R @ item_modal_embeddings) / interaction_counts


def fuse_modalities(*modal_embeddings):
    """
    Late fusion: average embeddings across all provided modalities.

    Parameters
    ----------
    *modal_embeddings : any number of (n, d) arrays

    Returns
    -------
    fused : (n, d) averaged embedding
    """
    return np.mean(modal_embeddings, axis=0)


def gumbel_softmax(prior, temperature):
    """
    Gumbel-Softmax relaxation for differentiable discrete sampling.

    Parameters
    ----------
    prior       : (K,) probability vector over K intents
    temperature : controls sharpness — lower = more discrete

    Returns
    -------
    soft_sample : (K,) relaxed one-hot vector
    """
    gumbel_noise = -np.log(-np.log(np.random.rand(*prior.shape) + 1e-20) + 1e-20)
    logits = (np.log(prior + 1e-20) + gumbel_noise) / temperature
    exp_logits = np.exp(logits - logits.max())
    return exp_logits / exp_logits.sum()
