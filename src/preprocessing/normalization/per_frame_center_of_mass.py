import unittest
import numpy as np

# TODO : finir center_of_mass avec ref_landmarks
# TODO : faire en sorte que ref_landmarks soit ':' par défaut
# TODO : modifier les tests
# 11,12,23,24 taking into account 0

# TODO ajouter la documentation

def get_center_of_mass(frame_matrix:np.ndarray, axis:int) -> np.ndarray:
    return np.mean(frame_matrix, axis=axis)

def center_video_matrix(matrix:np.ndarray, ref_landkarks:tuple[int]) -> np.ndarray:
    ref_matrix = matrix[:,ref_landkarks,:]
    return np.subtract(matrix, get_center_of_mass(ref_matrix, axis=1)[:,np.newaxis,:])

def scale_video_matrix(matrix:np.ndarray, ref_landkarks:tuple[int]) -> np.ndarray:
    all_norms = np.linalg.norm(matrix, axis=2)
    frame_norms = np.max(all_norms, axis=1)
    return np.divide(matrix, frame_norms[:, np.newaxis, np.newaxis])

def center_and_scale_video_matrix(matrix:np.ndarray, ref_landkarks:tuple[int]) -> np.ndarray:
    return scale_video_matrix(center_video_matrix(matrix, ref_landkarks=ref_landkarks), ref_landkarks=ref_landkarks)

class TestGetCenterOfMass(unittest.TestCase):
    def test_get_center_of_mass_basic(self):
        xy_matrix = np.array([[1, 2], [4, 5], [6, 7], [8, 9]], dtype=float)
        expected = np.array([4.75, 5.75])
        result = get_center_of_mass(xy_matrix, axis=0)
        np.testing.assert_array_equal(result, expected)

    def test_get_center_of_mass_single_point(self):
        xy_matrix = np.array([[3.5, -2.0]], dtype=float)
        expected = np.array([3.5, -2.0])
        result = get_center_of_mass(xy_matrix, axis=0)
        np.testing.assert_allclose(result, expected)

    def test_get_center_of_mass_negative_and_float_values(self):
        xy_matrix = np.array([[-1.0, 2.0], [3.0, -4.0], [5.0, 6.0]], dtype=float)
        expected = np.array([7/3, 4/3])
        result = get_center_of_mass(xy_matrix, axis=0)
        np.testing.assert_array_equal(result, expected)


class TestCenterVideoMatrix(unittest.TestCase):
    def test_center_video_matrix_3d_basic(self):
        xyz_matrix = np.array(
            [
                [[1, 2], [4, 5], [6, 7], [8, 9]],
                [[-1, -2], [2, 3], [5, 7], [9, 11]],
            ],
            dtype=float,
        )
        expected = np.array(
                        [
                [[1-4.75, 2-5.75], [4-4.75, 5-5.75], [6-4.75, 7-5.75], [8-4.75, 9-5.75]],
                [[-1-3.75, -2-4.75], [2-3.75, 3-4.75], [5-3.75, 7-4.75], [9-3.75, 11-4.75]],
            ],
        )
        result = center_video_matrix(xyz_matrix)
        np.testing.assert_array_equal(result, expected)

    def test_center_video_matrix_3d_single_frame(self):
        xyz_matrix = np.array(
            [[[3.5, -2.0], [7.0, 4.0], [1.0, 8.0]]],
            dtype=float,
        )
        expected = np.array([[[3.5-11.5/3, -2.0-10/3], [7.0-11.5/3, 4.0-10/3], [1.0-11.5/3, 8.0-10/3]]])
        result = center_video_matrix(xyz_matrix)
        np.testing.assert_array_equal(result, expected)

    def test_center_video_matrix_3d_has_zero_mean_after_centering(self):
        xyz_matrix = np.array(
            [
                [[10.0, -2.0], [4.0, 8.0], [-6.0, 0.0], [2.0, -6.0]],
                [[1.0, 1.0], [3.0, 5.0], [7.0, 9.0], [11.0, 13.0]],
            ],
            dtype=float,
        )
        expected = np.array([
                [[10.0-2.5, -2.0], [4.0-2.5, 8.0], [-6.0-2.5, 0.0], [2.0-2.5, -6.0]],
                [[1.0-5.5, 1.0-7.0], [3.0-5.5, 5.0-7.0], [7.0-5.5, 9.0-7.0], [11.0-5.5, 13.0-7.0]],
            ])
        centered = center_video_matrix(xyz_matrix)
        np.testing.assert_array_equal(expected,centered)


class TestScaleVideoMatrix(unittest.TestCase):
    def test_scale_video_matrix_basic(self):
        matrix = np.array(
            [
                [[3.0, 4.0], [0.0, 5.0], [6.0, 8.0]],
                [[-3.0, -4.0], [0.0, 10.0], [8.0, 6.0]],
            ],
            dtype=float,
        )
        expected = np.array(
            [
            [[0.3, 0.4], [0.0, 0.5], [0.6, 0.8]],
            [[-0.3, -0.4], [0.0, 1.0], [0.8, 0.6]],
            ],
            dtype=float,
        )
        result = scale_video_matrix(matrix)
        np.testing.assert_array_equal(result, expected)

    def test_scale_video_matrix_preserves_shape(self):
        matrix = np.array(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[5.0, 6.0], [7.0, 8.0]],
            ],
            dtype=float,
        )
        result = scale_video_matrix(matrix)
        self.assertEqual(result.shape, matrix.shape)

class TestCenterAndScaleVideoMatrix(unittest.TestCase):
    def test_center_and_scale_video_matrix_preserves_shape(self):
        matrix = np.random.default_rng(42).random((3, 5, 2))
        np.testing.assert_equal(matrix.shape, center_and_scale_video_matrix(matrix).shape)