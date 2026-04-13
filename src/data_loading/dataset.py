import torch
from torch.utils.data import Dataset
import pathlib

class ISLRDataset(Dataset):
    def __init__(self, landmarks_dir:pathlib.Path, transform:bool = False):
        None
    
    def __getitem__(self, index):
        video_landmarks_path =  