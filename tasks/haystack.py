import random

import torch
from torch.utils.data import Dataset


class NeedleHaystackDataset(Dataset):

    def __init__(self, num_samples, seq_len, vocab_size = 100):
        if seq_len < 5:
            raise ValueError(f"seq_len must be >= 5 to fit needle + query, got {seq_len}")
        self.num_samples =num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Reserved tokens
        self.pad_token = 0 
        self.start_token = 1
        self.end_token = 2
        self.key_indicator = 3
        self.query_token = 4

        self.data_start = 5

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):

        # The sequence is [noise..., KEY_INDICATOR, key, ...noise, QUERY], so the
        # needle and query consume 3 slots. Budget noise accordingly, otherwise
        # the emitted length is short of the requested seq_len.
        noise_len = self.seq_len - 3
        data = torch.randint(self.data_start, self.vocab_size, (noise_len,))

        # Generate Needle
        key = torch.randint(self.data_start, self.vocab_size, (1,)).item()        
        
        # Insert the Needle
        # Insert "[KEY_INDICATOR] [KEY]" at a random position
        insert_pos = random.randint(0, noise_len - 2)
        
        # Construct sequence
        # Part A: Noise before needle
        part_a = data[:insert_pos]
        
        # Part B: The Needle structure "[KEY_INDICATOR] [KEY]"
        needle_seq = torch.tensor([self.key_indicator, key])
        
        # Part C: Noise after needle
        part_c = data[insert_pos:]
        
        # Part D: The Query "[QUERY_TOKEN]" (Prompting the retrieval)
        query_seq = torch.tensor([self.query_token])
        
        # Combine
        input_seq = torch.cat([part_a, needle_seq, part_c, query_seq])
        
        # Create Target (Next token prediction)
        # We only care about the last token prediction being the key
        target = torch.full_like(input_seq, -100) # -100 is ignored by CrossEntropy
        target[-1] = key
        
        return input_seq, target