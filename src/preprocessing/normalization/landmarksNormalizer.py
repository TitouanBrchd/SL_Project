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
        file_name, ref_landmarks, input_landmarks_dir, output_landmarks_dir, normalization_func= task

        output_file_name = Path(file_name).stem + ".npy"
        landmarks_matrix = np.load(input_landmarks_dir/output_file_name)
        # TODO : est-ce qu'il faut que je mette les fonctions de center and scale en static ici ? Si plus tard je veux changer de normalisation, quelle est la meilleure manière de faire ?
        np.save(output_landmarks_dir/file_name, normalization_func(landmarks_matrix, ref_landmarks=ref_landmarks))



    def run(self):
        normalization_func = center_and_scale_video_matrix
        
        # Check if all landmarks in the input split_file have already been processed in the past : avoid useless computation
        if self.norm_iterations_summary.is_split_ended():
            print("FILE ALREADY DONE : exiting..")
            return

        # TODO vérifier toute cette histoire d'itérations : en particuliers pour start_time dans le cas ou c'est pas la première itérations mais qu'on a relancé le script un autre jour
        if self.norm_iterations_summary.is_resume:
            self.norm_iterations_summary.save_new_status(nb_videos_processes=0, issues_on_batch={}, start_time=dt.today())
            self.norm_iterations_summary.is_resume = False

        with open(self.config.split_file_path, 'r', encoding='utf-8', newline='') as split_csv:
            reader = csv.reader(split_csv)

            # Jump the header and previous computed lines
            reader = islice(reader, self.norm_iterations_summary.idx_first_row - 1, None) # "None" means until the end of the file
            output_landmarks_dir = self.config.processed_landmarks_dir
            tasks = ((row[1], self.ref_landmarks, self.config.landmarks_dir, output_landmarks_dir, normalization_func) for row in reader)

            nb_files_processes = 0
            with ThreadPool(processes=self.config.normalization_workers) as pool:

                for _ in pool.imap(LandmarksNormalizer.process_single_npy, tasks):
                    # TODO est-ce que nb_files_processes est partagé ? Est ce que le status incluera les autres sans un join() ?
                    nb_files_processes += 1
                
                    if nb_files_processes % 5 == 0:
                        self.norm_iterations_summary.save_current_status(nb_files_processes=nb_files_processes)

        self.norm_iterations_summary.save_last_status(nb_files_processes=nb_files_processes)