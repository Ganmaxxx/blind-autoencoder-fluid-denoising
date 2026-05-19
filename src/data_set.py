import torch
import numpy as np
from torch.utils.data import Dataset

class AirRamDataset(Dataset):
    def __init__(self, npy_file):
        super(AirRamDataset, self).__init__()
        self.data = np.load(npy_file) 
        
        self.max_val = self.data.max()
        self.data = self.data.astype(np.float32) / self.max_val
        self.data = torch.from_numpy(self.data).unsqueeze(1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_tensor = self.data[idx]
        return img_tensor, img_tensor