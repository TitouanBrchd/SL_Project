import csv
from dataclasses import dataclass
from datetime import datetime as dt
from itertools import islice
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from preprocessing.normalization.per_frame_center_of_mass import center_and_scale_video_matrix
from preprocessing.tools.preprocessingConfig import PreprocessingConfig
from preprocessing.tools.iterationsSummary import IterationsSummary



@dataclass
class LandmarksNormalizer():
    config:PreprocessingConfig
    ref_landmarks:tuple[int]
    norm_iterations_summary:IterationsSummary

    @staticmethod
    def process_single_npy(task:tuple):
        """Load, normalize, and save a single landmark file."""
        file_name, ref_landmarks, input_landmarks_dir, output_landmarks_dir, normalization_func = task
        output_file_name = Path(file_name).stem + ".npy"

        # Load the landmarks matrix which contains an extra feature : the visibility
        landmarks_matrix = np.load(input_landmarks_dir/output_file_name)

        # Cut the visibility before normalization and paste it before saving the matrix
        visibility_matrix = landmarks_matrix[:,:,-1:]
        normalized_matrix = normalization_func(landmarks_matrix[:,:,:-1], ref_landmarks=ref_landmarks)
        normalized_landmarks_matrix = np.concatenate([normalized_matrix, visibility_matrix], axis=2)
        
        np.save(output_landmarks_dir/output_file_name, normalized_landmarks_matrix)



    def run(self):
        """Process all landmarks with normalization using thread pool."""
        normalization_func = center_and_scale_video_matrix
        
        # Check if all landmarks in the input split_file have already been processed in the past : avoid useless computation
        if self.norm_iterations_summary.is_split_ended():
            print("FILE ALREADY DONE : exiting..")
            return

        if self.norm_iterations_summary.is_resume:
            self.norm_iterations_summary.save_new_status(start_time=dt.today())
            self.norm_iterations_summary.is_resume = False

        with open(self.config.split_file_path, 'r', encoding='utf-8', newline='') as split_csv:
            reader = csv.reader(split_csv)

            # Jump the header and previous computed lines
            reader = islice(reader, self.norm_iterations_summary.idx_start_row, None) # "None" means until the end of the file
            output_landmarks_dir = self.config.processed_landmarks_dir
            tasks = ((row[1], self.ref_landmarks, self.config.landmarks_dir, output_landmarks_dir, normalization_func) for row in reader)

            nb_files_processes = 0
            with ThreadPool(processes=self.config.normalization_workers) as pool:

                for _ in pool.imap(LandmarksNormalizer.process_single_npy, tasks):
                    nb_files_processes += 1
                
                    if nb_files_processes % 50 == 0:
                        self.norm_iterations_summary.save_current_status(nb_files_processed=nb_files_processes)

        self.norm_iterations_summary.save_last_status(nb_files_processed=nb_files_processes)