from dataclasses import dataclass
from pathlib import Path

# Frozen class to ensure the object is immutable after its creation
@dataclass(frozen=True)
class PreprocessingConfig:
    dataset_dir_path:Path
    split_file_name:str
    normalization_ref_landmarks:tuple[int]
    extraction_workers: int = 1 # multiprocessing
    normalization_workers: int = 1 # multithreading

    # Ensure the data_dir_path is not a str but a Path 
    def __post_init__(self):
            object.__setattr__(self, 'dataset_dir_path', Path(self.dataset_dir_path))
            self.landmarks_dir.mkdir(parents=True, exist_ok=True)

    # @property is usefull to transform the method into a computed attribute : object.method() -> object.method
    @property
    def videos_dir(self):
        return self.dataset_dir_path/"videos"

    @property
    def split_file_path(self):
        return self.dataset_dir_path/"splits"/self.split_file_name

    @property
    def landmarks_dir(self):
        return self.dataset_dir_path/"landmarks"/Path(self.split_file_name).stem
    
    @property
    def processed_landmarks_dir(self):
        proc_dir = self.dataset_dir_path / "processed_landmarks" / Path(self.split_file_name).stem
        proc_dir.mkdir(parents=True, exist_ok=True)
        return proc_dir

    @property
    def output_mp_summary_path(self):
        return self.dataset_dir_path/f"mediapipe_iterations_summary-{Path(self.split_file_name).stem}.json"

    @property
    def output_mp_issues_log_path(self):
        return self.dataset_dir_path/f"mediapipe_issues-{Path(self.split_file_name).stem}.jsonl"

    @property
    def output_norm_summary_path(self):
        return self.dataset_dir_path/f"normalization_iterations_summary-{Path(self.split_file_name).stem}.json"