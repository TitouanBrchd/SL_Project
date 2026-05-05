import unittest
import numpy as np

# TODO : modifier les tests
# 11,12,23,24 taking into account 0

# TODO ajouter la documentation

def get_center_of_mass(frame_matrix:np.ndarray, axis:int) -> np.ndarray:
    return np.mean(frame_matrix, axis=axis)

def center_video_matrix(matrix:np.ndarray, ref_landmarks:tuple[int]) -> np.ndarray:
    ref_matrix = matrix[:,ref_landmarks,:]
    return np.subtract(matrix, get_center_of_mass(ref_matrix, axis=1)[:,np.newaxis,:])

def scale_video_matrix(matrix:np.ndarray) -> np.ndarray:
    all_norms = np.linalg.norm(matrix, axis=2)
    frame_norms = np.max(all_norms, axis=1)
    return np.divide(matrix, frame_norms[:, np.newaxis, np.newaxis])

def center_and_scale_video_matrix(matrix:np.ndarray, ref_landmarks:tuple[int]) -> np.ndarray:
    return scale_video_matrix(center_video_matrix(matrix, ref_landmarks=ref_landmarks))
