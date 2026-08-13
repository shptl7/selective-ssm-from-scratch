import torch
import zipfile
import urllib.request
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader

class Enwik8Dataset(Dataset):
    def __init__(self, split='train', seq_len=1024, data_dir=None, verbose=True):
        """
        data_dir: where to find (or put) enwik8. Defaults to $MAMBA_DATA_DIR,
            then './data'. Set it when the default location is read-only, such as a
            mounted dataset directory.
        verbose: set False on non-zero DDP ranks to keep the log readable.

        Under DDP, have rank 0 construct this first (barrier around it) so the
        ranks do not race to download to the same path.
        """
        self._log = print if verbose else (lambda *a, **k: None)
        self.seq_len = seq_len
        self.data_dir = data_dir or os.environ.get('MAMBA_DATA_DIR') or 'data'
        self.file_path = os.path.join(self.data_dir, 'enwik8')
        zip_path = os.path.join(self.data_dir, 'enwik8.zip')

        # 1. Get the data. Prefer an already-extracted file, then a local zip,
        #    and only hit the network as a last resort - GPU machines often
        #    run with internet disabled, where downloading would just fail.
        if not os.path.exists(self.file_path):
            os.makedirs(self.data_dir, exist_ok=True)

            if not os.path.exists(zip_path):
                self._log("📉 Downloading enwik8 (~36MB zip)...")
                url = "http://mattmahoney.net/dc/enwik8.zip"
                # Download to a temp name and rename only on success, so an
                # interrupted download cannot leave a truncated file that the
                # next run mistakes for a valid archive.
                tmp = zip_path + ".part"
                try:
                    urllib.request.urlretrieve(url, tmp)
                    os.replace(tmp, zip_path)
                except Exception as e:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                    raise RuntimeError(
                        f"enwik8 not found at '{self.file_path}' and the download "
                        f"failed ({e}). Place enwik8 or enwik8.zip in "
                        f"'{self.data_dir}', or pass data_dir=... / set "
                        f"MAMBA_DATA_DIR to a directory that has it."
                    ) from e
            else:
                self._log(f"📦 Extracting existing {zip_path} (no download needed)...")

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

        # Keep the corpus as uint8 (90 MB) rather than int64 (720 MB) and widen
        # per item instead - it is held once per rank and once per dataloader
        # worker, so the 8x matters.
        self.data = torch.from_numpy(chunk.copy())

        self._log(f"📊 Loaded {split} set: {len(self.data)} tokens")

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
        # Widen uint8 -> int64 here: nn.Embedding and cross_entropy both need
        # Long, but only these seq_len+1 bytes have to be widened, not the corpus.
        chunk = self.data[start : start + self.seq_len + 1].long()

        # Input: tokens [0, ..., L-1]
        # Target: tokens [1, ..., L] (Next token prediction)
        x = chunk[:-1]
        y = chunk[1:]

        return x, y