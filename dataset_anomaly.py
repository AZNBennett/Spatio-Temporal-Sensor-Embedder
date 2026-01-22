import torch
import numpy as np

class FakeAnomalyWrapper(torch.utils.data.Dataset):
    def __init__(self, base_dataset, anomaly_prob=0.5, noise_std=0.1):
        self.base_dataset = base_dataset
        self.anomaly_prob = anomaly_prob
        self.noise_std = noise_std

    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, index):
        frames, targets = self.base_dataset[index]
        anomaly_true = np.random.rand() < self.anomaly_prob
        if anomaly_true:
            noise = torch.randn_like(frames) * self.noise_std
            frames = frames + noise
            label = torch.tensor([1.0])
        else:
            label = torch.tensor([0.0])

        return frames, label
