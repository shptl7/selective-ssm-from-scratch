import torch
import torch.nn as nn
import torch.optim as optim
from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = NeedleHaystackDataset(num_samples=10, seq_len=64, vocab_size=64) # Tiny seq len
loader = torch.utils.data.DataLoader(dataset, batch_size=1)
x, y = next(iter(loader)) # Get ONE batch
x, y = x.to(device), y.to(device)

print(f"🎯 Target Token: {y[0, -1].item()}")

# Model
model = SSMNet(vocab_size=64, d_model=128, n_layers=2, d_state=16).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.005) # Higher LR for debugging
criterion = nn.CrossEntropyLoss()

print("📉 Overfitting single batch...")
for i in range(100):
    optimizer.zero_grad()
    logits = model(x)
    
    # Loss on last token only
    loss = criterion(logits.view(-1, 64), y.view(-1))
    loss.backward()
    
    # Gradient Clipping (Crucial for Recurrent models)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    optimizer.step()
    
    if i % 10 == 0:
        print(f"Iter {i}: Loss {loss.item():.4f}")

# Check prediction
pred = logits[0, -1].argmax().item()
print(f"Final Prediction: {pred}")
print(f"Correct Answer: {y[0, -1].item()}")