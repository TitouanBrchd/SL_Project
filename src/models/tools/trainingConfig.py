from dataclasses import dataclass, asdict
import json
from pathlib import Path

# Frozen class to ensure the object is immutable after its creation
@dataclass(frozen=True)
class TrainingConfig:
    model_name:str
    runs_dir_path:Path
    dataset_dir_path:Path
    training_split_file_name:str
    validation_split_file_name:str
    label_mapping:str
    CPU_workers:int
    learning_rate:float
    batch_size:int
    num_epoch:int
    augmentation_prob:float
    dropout_prob:float
    noise_std:float
    

    def __post_init__(self):
            """Convert string paths to Path objects for immutable dataclass."""
            object.__setattr__(self, 'dataset_dir_path', Path(self.dataset_dir_path))
            object.__setattr__(self, 'runs_dir_path', Path(self.runs_dir_path))

    # @property is usefull to transform the method into a computed attribute : object.method() -> object.method
    @property
    def training_split_file_path(self):
        """Return path to training split CSV file."""
        return self.dataset_dir_path/"splits"/self.training_split_file_name
    
    @property
    def validation_split_file_path(self):
        """Return path to validation split CSV file."""
        return self.dataset_dir_path/"splits"/self.validation_split_file_name

    @property
    def label_mapping_path(self):
        """Return path to label mapping JSON file."""
        proc_dir = self.dataset_dir_path / "splits" / self.label_mapping
        return proc_dir
    
    @property
    def training_processed_landmarks_dir(self):
        """Return path to processed landmarks directory."""
        proc_dir = self.dataset_dir_path / "processed_landmarks" / Path(self.training_split_file_name).stem
        return proc_dir

    @property
    def validation_processed_landmarks_dir(self):
        """Return path to processed landmarks directory."""
        proc_dir = self.dataset_dir_path / "processed_landmarks" / Path(self.validation_split_file_name).stem
        return proc_dir

    def save_to_json(self, save_directory: Path):
        """Save configuration to JSON file in specified directory."""
        save_directory.mkdir(parents=True, exist_ok=True)
            
        file_path = save_directory / f"{self.model_name}_config.json"
        
        config_dict = asdict(self)
        
        config_dict['dataset_dir_path'] = str(config_dict['dataset_dir_path'])
        config_dict['runs_dir_path'] = str(config_dict['runs_dir_path'])
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4)