import torch
import zipfile
import urllib.request
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader

class Enwik8Dataset(Dataset):
    def __init__(self, split='train', seq_len=1024):
        self.seq_len = seq_len
        self.data_dir = 'data'
        self.file_path = os.path.join(self.data_dir, 'enwik8')
        zip_path = os.path.join(self.data_dir, 'enwik8.zip')

        # 1. Download if needed
        if not os.path.exists(self.file_path):
            os.makedirs(self.data_dir, exist_ok=True)
            print("📉 Downloading enwik8 (~36MB zip)...")
            url = "http://mattmahoney.net/dc/enwik8.zip"
            urllib.request.urlretrieve(url, zip_path)

            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)

        # 2. Load Data (Bytes 0-255)
        # We treat every byte as a token. Vocab size is exactly 256.
        data = np.fromfile(self.file_path, dtype=np.uint8)

        # 3. Split (90M Train, 5M Val, 5M Test)
        total_len = len(data)
        n_train = int(total_len * 0.9)
        n_val = int(total_len * 0.05)

        if split == 'train':
            chunk = data[:n_train]
        elif split == 'val':
            chunk = data[n_train:n_train + n_val]
        else:
            chunk = data[n_train + n_val:]

        self.data = torch.from_numpy(chunk.astype(np.int64))

        print(f"📊 Loaded {split} set: {len(self.data)} tokens")

    def __len__(self):
        # Each item needs seq_len inputs plus one shifted target, so the last
        # chunk is only usable if a (seq_len + 1)-th byte exists after it.
        # Truncating here beats silently aliasing the tail back to chunk 0.
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"index {idx} out of range for {len(self)} chunks")

        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1]

        # Input: tokens [0, ..., L-1]
        # Target: tokens [1, ..., L] (Next token prediction)
        x = chunk[:-1]
        y = chunk[1:]

        return x, y
