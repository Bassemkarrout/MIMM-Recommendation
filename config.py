# ─────────────────────────────────────────────
#  Global configuration for the MIMM project
# ─────────────────────────────────────────────

RANDOM_SEED   = 42

# Dataset dimensions
NUM_USERS     = 50
NUM_ITEMS     = 30
VISUAL_DIM    = 64
TEXT_DIM      = 32
EMBED_DIM     = 16
NUM_INTENTS   = 4

# Training hyperparameters
LEARNING_RATE = 0.005
L2_LAMBDA     = 0.001
TEMPERATURE   = 0.2
BATCH_SIZE    = 128
BPR_EPOCHS    = 60
MTL_EPOCHS    = 25

# Output directory for plots
OUTPUT_DIR    = "outputs/"
