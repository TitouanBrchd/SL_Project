SL_Project : Isolated Sign Language Recognition pipeline based on landmark extraction via MediaPipe and a deep learning model built with PyTorch.

Project Structure

data_loading/: Dataset loading and management modules (dataset.py).

models/: Neural network architectures, including the iSLRBiLSTM model and training configurations (trainingConfig.py).

preprocessing/: Landmark extraction via MediaPipe (holisticExtractor.py, tasks_skeleton.py) and normalization tools (landmarksNormalizer.py, per_frame_center_of_mass.py).

scripts/: Scripts for running the full pipeline (pipeline.py) and model training (train.py).

Tests (tests/)
tests_ISLRBiLSTM.py and tests_per_frame_center_of_mass.py: Unit tests for the model and preprocessing components.


Installation

This project uses uv for fast and reproducible Python dependency management. To set up the environment: uv sync
