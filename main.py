"""
main.py
-------
Orchestrates the full MIMM pipeline:
  1. Generate synthetic dataset
  2. Build multi-modal and graph-based embeddings
  3. Train with BPR + contrastive multi-task loss
  4. Evaluate with Recall / Precision / NDCG @ K
  5. Save all visualisation plots to outputs/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from config import (
    NUM_USERS, NUM_ITEMS, VISUAL_DIM, TEXT_DIM, EMBED_DIM,
    NUM_INTENTS, LEARNING_RATE, L2_LAMBDA, TEMPERATURE,
    BATCH_SIZE, BPR_EPOCHS, MTL_EPOCHS, RANDOM_SEED
)
from src.data        import generate_dataset, split_interactions
from src.embeddings  import (cosine_similarity_matrix, cf_recommend,
                              build_bipartite_adjacency, symmetric_normalise,
                              lightgcn_propagate, init_intent_matrix,
                              hypergraph_convolution, disentangle_by_intent)
from src.multimodal  import (linear_projection, aggregate_user_modal_embeddings,
                              fuse_modalities, gumbel_softmax)
from src.losses      import (augment_embeddings, infonce_loss, train_bpr,
                              train_multitask, sample_bpr_triples)
from src.evaluate    import evaluate_model, print_results_table
from src.visualise   import (plot_cf_similarity, plot_embeddings_pca,
                              plot_multimodal_norms, plot_lightgcn_norms,
                              plot_hypergraph_intents, plot_gumbel_softmax,
                              plot_ssl_similarity, plot_infonce, plot_bpr_curve,
                              plot_disentanglement, plot_multitask_curves,
                              plot_evaluation_metrics)

np.random.seed(RANDOM_SEED)

# ── 1. Dataset ────────────────────────────────────────────────────────────────
print("=" * 70)
print("DATASET PROPERTIES")
print("=" * 70)
R, visual_features, text_features, user_embeddings, item_embeddings = generate_dataset()
print(f"  Users: {NUM_USERS}  Items: {NUM_ITEMS}  "
      f"Interactions: {int(R.sum())}  Density: {R.mean()*100:.2f}%")

# ── 2. Collaborative Filtering ────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nCOLLABORATIVE FILTERING\n" + "=" * 70)
item_sim = cosine_similarity_matrix(R.T)
top_items, top_scores = cf_recommend(0, R, item_sim, top_k=5)
print("Top-5 recommendations for User 0:")
for rank, (item, score) in enumerate(zip(top_items, top_scores), 1):
    print(f"  Rank {rank}: Item {item:2d} | Score: {score:.4f}")
plot_cf_similarity(item_sim)

# ── 3. ID Embeddings (PCA visualisation) ─────────────────────────────────────
plot_embeddings_pca(user_embeddings, item_embeddings)

# ── 4. Multi-modal Feature Projection ────────────────────────────────────────
print("\n" + "=" * 70 + "\nMULTI-MODAL FEATURE EXTRACTION\n" + "=" * 70)
item_visual_proj = linear_projection(visual_features, VISUAL_DIM, EMBED_DIM, seed=1)
item_text_proj   = linear_projection(text_features,   TEXT_DIM,   EMBED_DIM, seed=2)
user_visual      = aggregate_user_modal_embeddings(R, item_visual_proj)
user_text        = aggregate_user_modal_embeddings(R, item_text_proj)
item_fused       = fuse_modalities(item_visual_proj, item_text_proj)
user_fused       = fuse_modalities(user_visual, user_text)
print(f"  Visual: {visual_features.shape} -> {item_visual_proj.shape}")
print(f"  Text:   {text_features.shape}   -> {item_text_proj.shape}")
plot_multimodal_norms(visual_features, text_features, item_visual_proj, item_text_proj)

# ── 5. LightGCN ───────────────────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nLightGCN PROPAGATION\n" + "=" * 70)
A        = build_bipartite_adjacency(R)
A_norm   = symmetric_normalise(A)
E0       = np.vstack([user_embeddings, item_embeddings])
E_gcn    = lightgcn_propagate(E0, A_norm, num_layers=2)
user_gcn = E_gcn[:NUM_USERS]
item_gcn = E_gcn[NUM_USERS:]
print(f"  Norm before: {np.linalg.norm(E0,    axis=1).mean():.4f}")
print(f"  Norm after:  {np.linalg.norm(E_gcn, axis=1).mean():.4f}")
plot_lightgcn_norms(E0, E_gcn)

# ── 6. Hypergraph Convolution ─────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nHYPERGRAPH CONVOLUTION\n" + "=" * 70)
C_user  = init_intent_matrix(EMBED_DIM, NUM_INTENTS)
C_item  = init_intent_matrix(EMBED_DIM, NUM_INTENTS)
E_u_hyp = hypergraph_convolution(user_visual, C_user)
E_i_hyp = hypergraph_convolution(item_visual_proj, C_item)
print(f"  Output shapes — user: {E_u_hyp.shape}  item: {E_i_hyp.shape}")
plot_hypergraph_intents(user_visual, C_user)

# ── 7. Gumbel-Softmax ─────────────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nGUMBEL-SOFTMAX\n" + "=" * 70)
prior      = np.array([0.50, 0.25, 0.15, 0.10])
temps      = [0.05, 0.2, 0.5, 1.0, 5.0]
avg_gs     = {t: np.mean([gumbel_softmax(prior, t) for _ in range(2000)], axis=0) for t in temps}
plot_gumbel_softmax(avg_gs, temps)

# ── 8. Self-Supervised Learning ───────────────────────────────────────────────
print("\n" + "=" * 70 + "\nSELF-SUPERVISED LEARNING\n" + "=" * 70)
view1   = augment_embeddings(user_gcn)
view2   = augment_embeddings(E_u_hyp)

def row_cosine(A, B):
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return (an * bn).sum(axis=1)

pos_sim = row_cosine(view1, view2)
neg_sim = row_cosine(view1, np.roll(view2, 7, axis=0))
print(f"  Positive pairs: mean={pos_sim.mean():.4f}  Negative pairs: mean={neg_sim.mean():.4f}")
plot_ssl_similarity(pos_sim, neg_sim)

# ── 9. InfoNCE Loss ───────────────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nInfoNCE LOSS\n" + "=" * 70)
tau_values    = [0.05, 0.1, 0.2, 0.5, 1.0]
losses_vs_tau = [infonce_loss(view1, view2, t) for t in tau_values]
A_ = np.random.randn(NUM_USERS, EMBED_DIM).astype(np.float32) * 0.5
B_ = np.random.randn(NUM_USERS, EMBED_DIM).astype(np.float32) * 0.5
infonce_curve = []
for _ in range(40):
    infonce_curve.append(infonce_loss(A_, B_, TEMPERATURE))
    A_ += 0.04 * (B_ - A_); B_ += 0.04 * (A_ - B_)
plot_infonce(infonce_curve, tau_values, losses_vs_tau)

# ── 10. BPR Training ──────────────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nBPR TRAINING\n" + "=" * 70)
Eu_trained, Ei_trained, bpr_curve = train_bpr(
    R, user_gcn.copy(), item_gcn.copy(),
    epochs=BPR_EPOCHS, lr=LEARNING_RATE, l2_lambda=L2_LAMBDA, batch_size=BATCH_SIZE
)
print(f"  Initial loss: {bpr_curve[0]:.4f}  Final loss: {bpr_curve[-1]:.4f}  "
      f"Improvement: {(bpr_curve[0]-bpr_curve[-1])/bpr_curve[0]*100:.1f}%")
plot_bpr_curve(bpr_curve)

# ── 11. Intent Disentanglement ────────────────────────────────────────────────
channels = disentangle_by_intent(user_visual, NUM_INTENTS)
plot_disentanglement(user_visual, channels)

# ── 12. Multi-Task Training ───────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nMULTI-TASK TRAINING\n" + "=" * 70)
lambda_values  = [0.001, 0.01, 0.05, 0.1]
mtl_curves     = {lam: train_multitask(R, epochs=MTL_EPOCHS, cl_lambda=lam) for lam in lambda_values}
plot_multitask_curves(mtl_curves, lambda_values)

# ── 13. Evaluation ────────────────────────────────────────────────────────────
print("\n" + "=" * 70 + "\nEVALUATION\n" + "=" * 70)
R_train, R_val, R_test = split_interactions(R)

pca_cf    = PCA(n_components=EMBED_DIM)
Eu_cf     = pca_cf.fit_transform(R)[:, :EMBED_DIM].astype(np.float32)
Ei_cf     = pca_cf.fit_transform(R.T)[:, :EMBED_DIM].astype(np.float32)
Eu_random = np.random.randn(NUM_USERS, EMBED_DIM).astype(np.float32)
Ei_random = np.random.randn(NUM_ITEMS, EMBED_DIM).astype(np.float32)

all_results = (
    evaluate_model(Eu_random,  Ei_random,  R_train, R_test, "Random")  +
    evaluate_model(Eu_cf,      Ei_cf,      R_train, R_test, "CF")      +
    evaluate_model(Eu_trained, Ei_trained, R_train, R_test, "BPR-MIMM")
)
df_results = print_results_table(all_results)
plot_evaluation_metrics(df_results, k=20)

print("\n" + "=" * 70)
print(f"Done. All plots saved to outputs/")
print("=" * 70)
