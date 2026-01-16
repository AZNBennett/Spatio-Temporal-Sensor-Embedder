import numpy as np
import torch
from torch.utils.data import Dataset
    
class MultimodalDataset(Dataset):
    def __init__(self, t_path, h_path, p_path, input_len=4, pred_len=4, start_idx=0, end_idx=None):
        super().__init__()

        temp = np.load(t_path)
        humid = np.load(h_path)
        pressure = np.load(p_path)

        multi = np.concatenate([temp, humid, pressure], axis=-1)
        data = torch.tensor(multi, dtype=torch.float32)

        if end_idx is None:
            end_idx = data.shape[0]

        self.data = data[start_idx:end_idx]
        self.input_len = input_len
        self.pred_len = pred_len
        self.total_len = input_len + pred_len

    def __len__(self):
        return self.data.shape[0] - self.total_len + 1
    
    def __getitem__(self, idx):
        window = self.data[idx : idx + self.total_len]
        cur = window[:self.input_len]
        pred = window[self.input_len:]
        cur = cur.permute(0, 3, 1, 2)
        pred = pred.permute(0, 3, 1, 2)
        return cur,pred