import torch
import torchaudio
import scipy.io.wavfile
from models.network import SSMNet

# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 256 # Mu-Law levels
D_MODEL = 256
N_LAYERS = 4
D_STATE = 64     # Audio needs deeper resonance than text!

# Load Model
model = SSMNet(VOCAB_SIZE, D_MODEL, N_LAYERS, d_state=D_STATE).to(device)
model.load_state_dict(torch.load("best_audio_model.pth"))
model.eval()

# Start with silence
input_seq = torch.zeros(1, 1).long().to(device) + 128 # 128 is "silence" in Mu-Law

print("🎵 Generating 5 seconds of audio (80k steps)...")
generated = []

with torch.no_grad():
    for i in range(16000 * 5): # 16kHz * 5 sec
        logits = model(input_seq)
        next_token_logits = logits[0, -1, :]
        
        # Sampling with temperature (lower = cleaner, higher = noisier)
        probs = torch.softmax(next_token_logits / 0.9, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        generated.append(next_token.item())
        
        # Autoregressive update
        input_seq = torch.cat([input_seq, next_token.unsqueeze(0)], dim=1)
        
        # Sliding window context (SSM can handle huge context, but keep it safe)
        if input_seq.shape[1] > 16000:
            input_seq = input_seq[:, -16000:]
            
        if i % 1000 == 0:
            print(f".", end="", flush=True)

# Decode
print("\n💾 Saving to output.wav")
tensor_out = torch.tensor(generated).unsqueeze(0) # (1, L)
decoder = torchaudio.transforms.MuLawDecoding(quantization_channels=256)
waveform = decoder(tensor_out)

# Save
torchaudio.save("output_ssm.wav", waveform, 16000)