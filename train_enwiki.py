"""
Byte-level language modelling on enwik8.

    python train_enwiki.py
"""

import math
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.network import SSMNet
from tasks.enwik8 import Enwik8Dataset

# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 256   # bytes 0-255
D_MODEL = 128
N_LAYERS = 4
D_STATE = 32
SEQ_LEN = 1024
BATCH_SIZE = 8
LR = 4e-4
EPOCHS = 1
EVAL_BATCHES = 50
LOG_EVERY = 100

print(f"🚀 Running on {device}")

train_dataset = Enwik8Dataset(split='train', seq_len=SEQ_LEN)
val_dataset = Enwik8Dataset(split='val', seq_len=SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = SSMNet(vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_layers=N_LAYERS, d_state=D_STATE).to(device)
print(f"🧠 Model Parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate():
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= EVAL_BATCHES:
            break
        x, y = x.to(device), y.to(device)
        total += criterion(model(x).view(-1, VOCAB_SIZE), y.view(-1)).item()
        n += 1
    model.train()
    return total / max(n, 1)


print("\n🔥 Training...\n")
best_val_loss = float('inf')
t_start = time.time()

for epoch in range(EPOCHS):
    model.train()
    for step, (x, y) in enumerate(train_loader, 1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % LOG_EVERY == 0:
            el = time.time() - t_start
            print(f"   epoch {epoch} step {step:<6} loss {loss.item():.4f} | "
                  f"BPC {loss.item()/math.log(2):.4f} | {el/3600:.1f}h")

    # Validate and keep the best weights at the end of every epoch.
    val = evaluate()
    print(f"📊 epoch {epoch} | val loss {val:.4f} | val BPC {val/math.log(2):.4f}")
    if val < best_val_loss:
        best_val_loss = val
        torch.save(model.state_dict(), "best_enwik8_model.pth")
        print(f"💾 Saved best_enwik8_model.pth (val BPC {val/math.log(2):.4f})")
