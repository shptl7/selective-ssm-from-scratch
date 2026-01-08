import torch

from models.network import SSMNet

# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 256
D_MODEL = 256
N_LAYERS = 4
D_STATE = 32
PROMPT = "The State Space Model is a new architecture that"
TOKENS = 500
TEMPERATURE = 0.8
MAX_CONTEXT = 2048

model = SSMNet(VOCAB_SIZE, D_MODEL, N_LAYERS, d_state=D_STATE).to(device)
try:
    model.load_state_dict(torch.load("best_enwik8_model.pth", map_location=device))
    print("✅ Loaded best_enwik8_model.pth")
except:
    print("⚠️ No weights found, using random init")
model.eval()

# Bytes 0-255, matching the enwik8 tokenization.
input_ids = list(PROMPT.encode("utf-8"))
input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)  # (1, L)

print(f"\n📝 Prompt: {PROMPT}")
print("🤖 Generating...", end=" ", flush=True)

generated = []
with torch.no_grad():
    for _ in range(TOKENS):
        logits = model(input_tensor)
        probs = torch.softmax(logits[0, -1, :] / TEMPERATURE, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated.append(next_token.item())

        input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
        # Sliding window context (SSM can handle huge context, but keep it safe)
        if input_tensor.shape[1] > MAX_CONTEXT:
            input_tensor = input_tensor[:, -MAX_CONTEXT:]

print(bytes(generated).decode("utf-8", errors="replace"))
