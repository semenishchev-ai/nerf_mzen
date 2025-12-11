import torch
from torch.utils.data import Dataset
import os
import imageio
import numpy as np
import json

class MZenDataset(Dataset):
    def __init__(self, data_dir, split='train', downsample=1.0):
        self.data_dir = data_dir
        self.split = split
        self.downsample = downsample
        
        self.image_paths = []
        self.meta_data = []
        
        json_path = os.path.join(data_dir, 'dataset.json')
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Metadata file not found: {json_path}")
            
        with open(json_path, 'r') as f:
            self.meta = json.load(f)
            
        self.frames = self.meta['frames']
        
        self.frames.sort(key=lambda x: x['file_path'])
        
        self.all_images = []
        self.all_zooms = []
        
        print(f"Loading {len(self.frames)} images...")
        for frame in self.frames:
            fname = os.path.join(data_dir, frame['file_path'])
            img = imageio.imread(fname)
            img = (np.array(img) / 255.0).astype(np.float32)
            
            if self.downsample != 1.0:
                pass
                
            self.all_images.append(torch.from_numpy(img))
            self.all_zooms.append(frame['zoom'])
            
        self.all_images = torch.stack(self.all_images)
        self.all_zooms = torch.tensor(self.all_zooms, dtype=torch.float32)
        
        self.H, self.W = self.all_images.shape[1:3]
        
        self.wide_field_indices = [i for i, z in enumerate(self.all_zooms) if z < 1.1]
        self.zoom_in_indices = [i for i, z in enumerate(self.all_zooms) if z >= 1.1]
        
        print(f"Loaded {len(self.all_images)} images.")
        print(f"Wide-field: {len(self.wide_field_indices)}, Zoom-in: {len(self.zoom_in_indices)}")

    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, idx):
        return {
            'image': self.all_images[idx],
            'zoom': self.all_zooms[idx],
            'idx': idx
        }
