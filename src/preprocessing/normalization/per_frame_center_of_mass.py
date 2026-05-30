import unittest
import numpy as np

def get_center_of_mass(frame_matrix: np.ndarray, axis: int) -> np.ndarray:
    """Compute mean of frame matrix along given axis."""
    return np.mean(frame_matrix, axis=axis)

def center_video_matrix(matrix: np.ndarray, ref_landmarks: tuple[int]) -> np.ndarray:
    """Center video matrix by subtracting mean of reference landmarks."""
    ref_matrix = matrix[:, ref_landmarks, :]
    return np.subtract(matrix, get_center_of_mass(ref_matrix, axis=1)[:, np.newaxis, :])

def scale_video_matrix(matrix: np.ndarray) -> np.ndarray:
    """Scale video matrix by max norm per frame."""
    all_norms = np.linalg.norm(matrix, axis=2)

    # Keep the max norm per frame and add old axis to have a 3D matrix
    frame_norms = np.max(all_norms, axis=1)[:, np.newaxis, np.newaxis]
    
    # Avoid division by 0 when frame has no hands detected
    return np.divide(matrix, frame_norms, out=np.zeros_like(matrix), where=(frame_norms != 0))

def center_and_scale_video_matrix(matrix: np.ndarray, ref_landmarks: tuple[int]) -> np.ndarray:
    """Center and scale video matrix."""
    return scale_video_matrix(center_video_matrix(matrix, ref_landmarks=ref_landmarks))
