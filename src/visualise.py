"""
visualise.py
------------
All plotting and visualisation utilities.
Each function saves its figure to the OUTPUT_DIR defined in config.py.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import os

from config import OUTPUT_DIR, NUM_INTENTS

os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(filename):
    """Tighten layout and save figure to OUTPUT_DIR."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved: {filename}]")


def plot_cf_similarity(item_similarity, n=15):
    """Heatmap of item-item cosine similarity for the first n items."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        item_similarity[:n, :n], annot=False, cmap="Blues", ax=ax,
        xticklabels=[f"I{i}" for i in range(n)],
        yticklabels=[f"I{i}" for i in range(n)]
    )
    ax.set_title(f"Item-Item Cosine Similarity (first {n} items)")
    ax.set_xlabel("Items"); ax.set_ylabel("Items")
    _save("concept1_cf_similarity.png")


def plot_embeddings_pca(user_embeddings, item_embeddings):
    """2-D PCA scatter of user and item ID embeddings."""
    all_embeddings = np.vstack([user_embeddings, item_embeddings])
    coords = PCA(n_components=2).fit_transform(all_embeddings)
    n_users = user_embeddings.shape[0]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(coords[:n_users, 0], coords[:n_users, 1], c="steelblue", label="Users",  alpha=0.7, s=60, marker="o")
    ax.scatter(coords[n_users:, 0], coords[n_users:, 1], c="coral",     label="Items",  alpha=0.7, s=60, marker="^")
    ax.set_title("User & Item Embeddings — PCA 2D")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
    _save("concept2_embeddings_pca.png")


def plot_multimodal_norms(visual_features, text_features, visual_projected, text_projected):
    """Histograms of feature norms before and after projection."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(np.linalg.norm(visual_features,    axis=1), bins=15, alpha=0.6, label="Visual", color="blue")
    axes[0].hist(np.linalg.norm(text_features,      axis=1), bins=15, alpha=0.6, label="Text",   color="green")
    axes[0].set_title("Feature Norms Before Projection"); axes[0].legend(); axes[0].set_xlabel("L2 Norm")

    axes[1].hist(np.linalg.norm(visual_projected,   axis=1), bins=15, alpha=0.6, label="Visual", color="blue")
    axes[1].hist(np.linalg.norm(text_projected,     axis=1), bins=15, alpha=0.6, label="Text",   color="green")
    axes[1].set_title("Feature Norms After Projection"); axes[1].legend(); axes[1].set_xlabel("L2 Norm")
    _save("concept3_multimodal_fusion.png")


def plot_lightgcn_norms(embeddings_before, embeddings_after):
    """Histogram comparing embedding norms before and after LightGCN propagation."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(np.linalg.norm(embeddings_before, axis=1), bins=20, alpha=0.6, label="Before LightGCN", color="orange")
    ax.hist(np.linalg.norm(embeddings_after,  axis=1), bins=20, alpha=0.6, label="After LightGCN",  color="purple")
    ax.set_title("Embedding Norm: Before vs After LightGCN")
    ax.legend(); ax.set_xlabel("L2 Norm")
    _save("concept4_lightgcn_norms.png")


def plot_hypergraph_intents(user_visual_embeddings, intent_matrix):
    """Intent assignment heatmap and user-per-intent bar chart."""
    intent_scores = user_visual_embeddings @ intent_matrix
    dominant_intent = intent_scores.argmax(axis=1)
    counts = pd.Series(dominant_intent).value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(intent_scores[:20], cmap="YlOrRd", ax=axes[0],
                xticklabels=[f"K{k}" for k in range(NUM_INTENTS)],
                yticklabels=[f"U{u}" for u in range(20)])
    axes[0].set_title("Intent Assignment Matrix (first 20 users)")

    counts.plot(kind="bar", ax=axes[1], color="teal", edgecolor="black")
    axes[1].set_title("Users per Intent"); axes[1].set_xlabel("Intent")
    axes[1].tick_params(axis="x", rotation=0)
    _save("concept5_hypergraph_intents.png")


def plot_gumbel_softmax(avg_outputs, temperatures):
    """Bar charts of Gumbel-Softmax output distributions across temperatures."""
    fig, axes = plt.subplots(1, len(temperatures), figsize=(16, 4), sharey=True)
    colours = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]
    for ax, tau in zip(axes, temperatures):
        ax.bar([f"K{k}" for k in range(NUM_INTENTS)], avg_outputs[tau],
               color=colours, edgecolor="black")
        ax.set_title(f"tau={tau}"); ax.set_xlabel("Intent"); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Probability")
    fig.suptitle("Gumbel-Softmax at Different Temperatures")
    _save("concept6_gumbel_softmax.png")


def plot_ssl_similarity(positive_similarities, negative_similarities):
    """Histogram comparing cosine similarity of positive vs negative pairs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(positive_similarities, bins=20, alpha=0.7, color="green", label="Positive (same user)")
    ax.hist(negative_similarities, bins=20, alpha=0.7, color="red",   label="Negative (diff user)")
    ax.set_title("SSL: Cosine Similarity of Pairs")
    ax.legend(); ax.set_xlabel("Cosine Similarity")
    _save("concept7_ssl_similarity.png")


def plot_infonce(loss_curve, temperatures, losses_per_tau):
    """InfoNCE training curve and temperature sensitivity plots."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(range(1, len(loss_curve) + 1), loss_curve, color="purple", marker="o", markersize=4)
    axes[0].set_title("InfoNCE Loss (Simulated Training)"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3)

    axes[1].plot(temperatures, losses_per_tau, color="darkorange", marker="s", markersize=8)
    axes[1].set_title("InfoNCE Loss vs Temperature"); axes[1].set_xlabel("tau"); axes[1].grid(alpha=0.3)
    _save("concept8_infonce_loss.png")


def plot_bpr_curve(loss_curve):
    """BPR loss convergence over training epochs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(loss_curve) + 1), loss_curve, color="crimson", marker="o", markersize=3)
    ax.set_title("BPR Loss During Training")
    ax.set_xlabel("Epoch"); ax.set_ylabel("BPR Loss"); ax.grid(alpha=0.3)
    _save("concept9_bpr_loss.png")


def plot_disentanglement(user_embeddings, channels):
    """PCA plots comparing mixed embeddings vs per-intent disentangled channels."""
    pca = PCA(n_components=2)
    fig, axes = plt.subplots(1, NUM_INTENTS + 1, figsize=(16, 4))
    coords = pca.fit_transform(user_embeddings)
    axes[0].scatter(coords[:, 0], coords[:, 1], c="gray", alpha=0.7, s=40)
    axes[0].set_title("Mixed"); axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")

    intent_colours = ["steelblue", "coral", "green", "purple"]
    for k, channel in enumerate(channels):
        coords_k = pca.fit_transform(channel)
        axes[k + 1].scatter(coords_k[:, 0], coords_k[:, 1], c=intent_colours[k], alpha=0.7, s=40)
        axes[k + 1].set_title(f"Intent {k}"); axes[k + 1].set_xlabel("PC1")
    fig.suptitle("PCA: Mixed vs Disentangled Embeddings")
    _save("concept10_disentanglement.png")


def plot_multitask_curves(curves_per_lambda, lambda_values, highlight_lambda=0.01):
    """Multi-task total loss curves per lambda, and decomposed loss for one lambda."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for lam in lambda_values:
        axes[0].plot(curves_per_lambda[lam]["total"], label=f"lam1={lam}", marker="o", markersize=3)
    axes[0].set_title("MTL Total Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    selected = curves_per_lambda[highlight_lambda]
    epochs = range(1, len(selected["bpr"]) + 1)
    axes[1].plot(epochs, selected["bpr"],   color="crimson",    label="BPR")
    axes[1].plot(epochs, selected["cl"],    color="steelblue",  label="CL")
    axes[1].plot(epochs, selected["total"], color="black", linestyle="--", label="Total")
    axes[1].set_title(f"Loss Decomposition (lam1={highlight_lambda})")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    _save("concept11_multitask_loss.png")


def plot_evaluation_metrics(df_results, k=20):
    """Bar charts of Recall, Precision, NDCG at K for each evaluated model."""
    df_k = df_results[df_results["K"] == k].reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colours = ["#4e79a7", "#f28e2b", "#e15759"]

    for ax, metric in zip(axes, ["Recall@K", "Precision@K", "NDCG@K"]):
        bars = ax.bar(df_k["Model"], df_k[metric], color=colours, edgecolor="black", width=0.5)
        ax.set_title(f"{metric} at K={k}")
        ax.set_ylim(0, max(df_k[metric].max() * 1.4, 0.01))
        ax.tick_params(axis="x", rotation=12)
        for bar, val in zip(bars, df_k[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f"{val:.4f}", ha="center", fontsize=9)
    fig.suptitle(f"Recommendation Metrics at K={k}", fontsize=13)
    _save("concept12_evaluation_metrics.png")
