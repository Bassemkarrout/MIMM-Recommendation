"""
evaluate.py
-----------
Ranking evaluation metrics for recommendation systems:
  - Recall@K
  - Precision@K
  - NDCG@K (Normalised Discounted Cumulative Gain)
"""

import numpy as np
import pandas as pd


def get_top_k_recommendations(user_embeddings, item_embeddings, R_train, k=20):
    """
    Compute top-K recommended items for all users, masking training interactions.

    Parameters
    ----------
    user_embeddings : (NUM_USERS, d)
    item_embeddings : (NUM_ITEMS, d)
    R_train         : training interaction matrix — seen items are masked out
    k               : number of recommendations per user

    Returns
    -------
    recommendations : (NUM_USERS, K) array of item indices
    """
    scores = user_embeddings @ item_embeddings.T
    scores -= R_train * 1e9                            # mask training items
    return np.argsort(-scores, axis=1)[:, :k]


def recall_at_k(recommended, relevant):
    """Fraction of relevant items that appear in the recommendation list."""
    return len(set(recommended) & set(relevant)) / len(relevant) if relevant else 0.0


def precision_at_k(recommended, relevant, k):
    """Fraction of recommended items that are relevant."""
    return len(set(recommended) & set(relevant)) / k


def ndcg_at_k(recommended, relevant, k):
    """
    Normalised Discounted Cumulative Gain at rank K.
    Rewards relevant items appearing higher in the list.
    """
    dcg  = sum(1 / np.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(user_embeddings, item_embeddings, R_train, R_test, model_name, k_values=(5, 10, 20)):
    """
    Evaluate a model at multiple values of K.

    Parameters
    ----------
    user_embeddings : (NUM_USERS, d)
    item_embeddings : (NUM_ITEMS, d)
    R_train         : training interactions (masked during scoring)
    R_test          : held-out test interactions (ground truth)
    model_name      : label for the model (used in results table)
    k_values        : tuple of K values to evaluate at

    Returns
    -------
    rows : list of dicts, one per K value, with Recall, Precision, NDCG
    """
    rows = []
    for k in k_values:
        recommendations = get_top_k_recommendations(user_embeddings, item_embeddings, R_train, k)
        recall_scores, precision_scores, ndcg_scores = [], [], []

        for u in range(R_test.shape[0]):
            relevant = list(np.where(R_test[u] == 1)[0])
            if not relevant:
                continue
            rec = list(recommendations[u])
            recall_scores.append(recall_at_k(rec, relevant))
            precision_scores.append(precision_at_k(rec, relevant, k))
            ndcg_scores.append(ndcg_at_k(rec, relevant, k))

        rows.append({
            "Model"      : model_name,
            "K"          : k,
            "Recall@K"   : round(np.mean(recall_scores),    4),
            "Precision@K": round(np.mean(precision_scores), 4),
            "NDCG@K"     : round(np.mean(ndcg_scores),      4),
        })
    return rows


def print_results_table(all_rows):
    """Pretty-print evaluation results as a DataFrame."""
    df = pd.DataFrame(all_rows)
    print("\nEvaluation Results:")
    print(df.to_string(index=False))
    return df
