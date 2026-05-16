import torch

BATCH_SIZE = 2
EPOCHS = 5
LR = 1e-4
MAX_TEXT_LEN = 32
NUM_CLASSES = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"