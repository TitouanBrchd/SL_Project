"""Dataset class for loading and augmenting sign language landmarks."""

import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
import numpy as np

class ISLRDataset(Dataset):
    def __init__(self, split_file:Path, label_mapping:Path, processed_landmarks_dir:Path, is_training:bool = False, augmentation_prob:float = 0.5, dropout_prob:float = 0.1, noise_std:float = 0.01):
        """Initialize dataset.
        Args:
            split_file: CSV with "Video file" and "Gloss".
            label_mapping: JSON mapping gloss->int.
            processed_landmarks_dir: directory with .npy landmark files.
            is_training: enable augmentation if True.
        """
        landmarks_df = pd.read_csv(split_file, usecols=["Video file", "Gloss"])
        video_files = landmarks_df["Video file"]
        glosses = landmarks_df["Gloss"]

        with open(label_mapping, 'r') as label_mapping_file: 
            label_mapping = json.load(label_mapping_file)
        
        self.samples = [(Path(v).stem + ".npy", label_mapping[g]) for v,g in zip(video_files, glosses)]
        self.landmarks_dir = processed_landmarks_dir
        self.is_training = is_training
        self.augmentation_prob = augmentation_prob
        self.dropout_prob = dropout_prob
        self.noise_std = noise_std

    def __len__(self):
        """Return number of samples."""
        return len(self.samples)

    def augment_data(self, landmarks):
        """Apply random augmentations to landmarks.
        Args:
            landmarks: Tensor of shape (T, K, 2).
        Returns:
            Augmented landmarks tensor.
        """

        # Jittering (Gaussian noise)
        if torch.rand(1).item() < self.augmentation_prob :
            noise = torch.randn_like(landmarks) * self.noise_std
            landmarks += noise

        # Scaling
        if torch.rand(1).item() < self.augmentation_prob :
            scaling_factor = 0.8 + 0.4 * torch.rand(1)
            landmarks *= scaling_factor

        # Temporal dropout : 
        if torch.rand(1).item() < self.augmentation_prob :
            nb_frames = landmarks.shape[0]
            drop_mask = torch.rand(nb_frames) > self.dropout_prob
            landmarks = landmarks * drop_mask.unsqueeze(1).unsqueeze(2)
            
        return landmarks

    def __getitem__(self, idx):
        """Load sample (landmarks, label). Apply augmentation if training."""
        s = self.samples[idx]
        
        landmarks_path = self.landmarks_dir/s[0]
        landmarks  = torch.tensor(np.load(landmarks_path), dtype=torch.float32)
        if self.is_training:
            landmarks = self.augment_data(landmarks)
        
        label = s[1]
        label = torch.tensor(label, dtype=torch.int64) # nn.CrossEntropyLoss need a Long type of tensor.

        return landmarks, label
    
    @staticmethod
    def collate_fn(batch:list[tuple]):
        """Pad sequences and return (padded_sequences, lengths, labels)."""
        sequences = [item[0] for item in batch]
        labels = [item[1] for item in batch]

        lengths = torch.tensor([len(s) for s in sequences])

        padded_sequences = pad_sequence(sequences=sequences, batch_first=True, padding_value=0.0)

        return padded_sequences, lengths, torch.tensor(labels)
