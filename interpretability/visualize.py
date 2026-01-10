import matplotlib.pyplot as plt
import seaborn as sns
import torch

from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 64
SEQ_LEN = 128

model = SSMNet(VOCAB_SIZE, d_model=64, n_layers=2).to(device)
# model.load_state_dict(torch.load("best_haystack_model.pth", map_location=device))
model.eval()

# Sample from the same task the model was trained on.
dataset = NeedleHaystackDataset(num_samples=1, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE)
x, y = dataset[0]
x = x.unsqueeze(0).to(device)

# Reach into the first block: layers[0][0] is the norm, layers[0][1] the SSM.
norm, layer = model.layers[0]

with torch.no_grad():
    h = model.embedding(x)
    out, internals = layer(norm(h), return_internals=True)

# Delta (the gate): (1, L, d_inner) -> average over channels for a per-token score
delta = internals["delta"].squeeze(0).float().cpu().numpy()
delta_avg = delta.mean(axis=1)
tokens = x.squeeze(0).cpu().numpy()

# Token 3 is the key indicator; noise tokens start at 5, so it is unambiguous.
needle_idx = (tokens == dataset.key_indicator).nonzero()[0]

plt.figure(figsize=(15, 6))

plt.subplot(2, 1, 1)
plt.plot(delta_avg, label=r"Average Gate ($\Delta$)", color="orange", linewidth=2)
if len(needle_idx) > 0:
    plt.axvline(x=needle_idx[0], color="r", linestyle="--", label="Needle (Key)")
plt.title(r"The SSM 'Gate' ($\Delta$) opens at the needle")
plt.ylabel(r"Gate Openness ($\Delta$)")
plt.xlabel("Sequence Position")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
sns.heatmap(delta.T, cmap="viridis", cbar_kws={"label": "Gate Magnitude"})
plt.title("Fine-Grained Gating Activity (Channels vs Time)")
plt.xlabel("Sequence Position")
plt.ylabel("Channel Index")

plt.tight_layout()
plt.savefig("interpretability_plot.png")
print("✅ Created 'interpretability_plot.png'")
