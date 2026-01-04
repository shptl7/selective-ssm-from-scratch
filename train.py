import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 1024
VOCAB_SIZE = 64
D_MODEL = 64
N_LAYERS = 2
BATCH_SIZE = 32
LR = 3e-3
EPOCHS = 10

print(f"🚀 Running on {device}")

dataset = NeedleHaystackDataset(num_samples=2000, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = SSMNet(vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_layers=N_LAYERS).to(device)
print(f"🧠 {sum(p.numel() for p in model.parameters()):,} parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

print("\n🔥 Starting Training...")
best_loss = float("inf")
for epoch in range(EPOCHS):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
        # Gradient Clipping (Crucial for Recurrent models)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()

    avg = total / len(loader)
    print(f"Epoch {epoch + 1}/{EPOCHS} | loss {avg:.4f}")
    if avg < best_loss:
        best_loss = avg
        torch.save(model.state_dict(), "best_haystack_model.pth")
        print("💾 Saved best_haystack_model.pth")
