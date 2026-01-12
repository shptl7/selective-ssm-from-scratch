import torch
import torchaudio
import glob
import os
from torch.utils.data import Dataset

class MuLawAudioDataset(Dataset):
    def __init__(self, folder_path, seq_len = 16000, sample_rate = 16000):
        self.seq_len = seq_len
        self.sample_rate = sample_rate
        self.files = glob.glob(os.path.join(folder_path, "*.wav"))
        print(f"🎤 Found {len(self.files)} audio files in {folder_path}")

        # Mu-law encoding turns -1.0 to 1.0 into 0 to 255
        self.encoding - torchaudio.transforms.MuLawEncoding(quantization_channels=256)

    def __len__(self):
        return len(self.files) * 100

    def __getitem__(self,idx):
        # pick random file
        file_path = self.files[idx % len(self.files)]

        # load waveform
        waveform, sr = torchaudio.load(file_path) 

        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
            
        # Mix to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Crop random segment
        length = waveform.shape[1]
        if length <= self.seq_len + 1:
            # Pad if too short
            pad = torch.zeros(1, self.seq_len + 1 - length)
            waveform = torch.cat([waveform, pad], dim=1)
        else:
            # Random crop
            start = torch.randint(0, length - self.seq_len - 1, (1,)).item()
            waveform = waveform[:, start : start + self.seq_len + 1]
            
        # Encode to 0-255
        # Output shape: (1, L)
        encoded = self.encoding(waveform)
        
        # Flatten to (L)
        data = encoded.squeeze(0).long()
        
        x = data[:-1]
        y = data[1:]
        
        return x, y