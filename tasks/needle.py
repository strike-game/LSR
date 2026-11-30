import random
import torch


class NeedleDataset:
    def __init__(self, length: int, num_samples: int, seed: int = 42,
                 num_needles: int = 1, vocab_size: int = 64,
                 distractor_range: tuple = (1, 16), value_start: int = 32,
                 num_values: int = 16):
        self.length = length
        self.num_samples = num_samples
        self.num_needles = num_needles
        self.vocab_size = vocab_size
        self.distractor_range = distractor_range
        self.value_start = value_start
        self.num_values = num_values
        self.rng = random.Random(seed)
        self._generate()

    def _generate(self):
        data = []
        labels = []
        depths = []
        for _ in range(self.num_samples):
            sample = [self.rng.randint(*self.distractor_range)
                      for _ in range(self.length)]
            targets = []
            for needle in range(self.num_needles):
                value_id = self.rng.randint(self.value_start,
                                            self.value_start + self.num_values - 1)
                key_id = 17 + needle
                if key_id >= self.value_start:
                    key_id = 17
                targets.append(value_id)
                depth = self.rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
                pos = int(depth * self.length)
                pos = min(max(pos, 2), self.length - 3)
                sample[pos] = key_id
                sample[pos + 1] = value_id
            query_pos = self.length - 1
            sample[query_pos] = 17
            label = targets[0]
            data.append(torch.tensor(sample, dtype=torch.long))
            labels.append(label)
            depths.append(depth if self.num_needles else 0.0)

        self.input_ids = torch.stack(data)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.depths = torch.tensor(depths, dtype=torch.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.input_ids[idx], self.labels[idx]

    def batch(self, indices, device):
        ids = self.input_ids[indices].to(device)
        labels = self.labels[indices].to(device)
        return ids, labels
