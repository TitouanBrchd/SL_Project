from dataclasses import dataclass
from preprocessing.tools.preprocessingConfig import PreprocessingConfig
from preprocessing.tools.iterationsSummary import IterationsSummary
from pathlib import Path
from datetime import datetime as dt
import csv
from itertools import islice
from multiprocessing import Pool
import mediapipe as mp
from preprocessing.tools.issue_codes import issue_code
import numpy as np
import cv2
from time import time

@dataclass
class HollisticExtractor():
    config:PreprocessingConfig
    mp_iterations_summary:IterationsSummary

    # Use static method to cut link with self because of the serialization needed for parallelization
    @staticmethod
    def init_worker():
        """Initialize a global Mediapipe Holistic worker for the process."""
        global worker_holistic

        # Opening holistic mediapipe model
        worker_holistic = mp.solutions.holistic.Holistic(static_image_mode=False,
                                                        model_complexity=2,
                                                        refine_face_landmarks=False,
                                                        min_detection_confidence=0.5,
                                                        min_tracking_confidence=0.5
                                                        )
    @staticmethod
    def process_mp_results(results):
        """Convert mediapipe results to a (535,3) landmark array and list of issue codes."""
        frame_landmark_matrix = np.zeros((535, 3))
        frame_issues = []
        # Save all landmarks in the landmarks matrix
        if results.pose_landmarks:
            # Skip the points bellow the waist
            for i in range(25):
                frame_landmark_matrix[i, 0] = results.pose_landmarks.landmark[i].x
                frame_landmark_matrix[i, 1] = results.pose_landmarks.landmark[i].y
        else:
            frame_issues.append(issue_code("NoPoseLandmarks"))

        if results.right_hand_landmarks:
            for i,landmark in enumerate(results.right_hand_landmarks.landmark):
                frame_landmark_matrix[25 + i, 0] = landmark.x
                frame_landmark_matrix[25 + i, 1] = landmark.y
                frame_landmark_matrix[25 + i, 2] = landmark.visibility
        else:
            frame_issues.append(issue_code("NoRightHandLandmarks"))

        if results.left_hand_landmarks:
            for i,landmark in enumerate(results.left_hand_landmarks.landmark):
                frame_landmark_matrix[36 + i, 0] = landmark.x
                frame_landmark_matrix[36 + i, 1] = landmark.y
                frame_landmark_matrix[36 + i, 2] = landmark.visibility
        else:
            frame_issues.append(issue_code("NoLeftHandLandmarks"))

        if results.face_landmarks:
            for i,landmark in enumerate(results.face_landmarks.landmark):
                frame_landmark_matrix[57 + i, 0] = landmark.x
                frame_landmark_matrix[57 + i, 1] = landmark.y 
                frame_landmark_matrix[57 + i, 2] = landmark.visibility
        else:
            frame_issues.append(issue_code("NoFaceLandmarks"))

        return frame_landmark_matrix, frame_issues

    @staticmethod
    def extract_mp_landmarks_from_video(video:cv2.VideoCapture) -> tuple[np.array, dict]:
        """Extract mediapipe landmarks for all frames, return trimmed landmarks array and issues dict."""
        global worker_holistic
        worker_holistic.reset()

        # Initialization
        nb_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        landmarks_matrix = np.zeros((nb_frames, 535, 3))

        issues_on_video = {}
        frame_has_any_hand = [] # used only to crop the video
        for idx_frame in range(nb_frames):
            ret, image = video.read()

            # Tries if the frame has been correctly red
            if not ret:
                issues_on_video[idx_frame] = [issue_code("FrameNotOpen")]
                frame_has_any_hand.append(False)
            else:
                # Launch model inference on the RGB frame
                results = worker_holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                frame_has_any_hand.append((results.left_hand_landmarks is not None) or (results.right_hand_landmarks is not None))
                landmarks_matrix[idx_frame,:,:], issues_on_video[idx_frame] = HollisticExtractor.process_mp_results(results)

        # Cut useless part of the video (before first hand appears and after last hand disapears)
        try:
            first_idx_with_hand = frame_has_any_hand.index(True)
            first_idx_matrix = max(first_idx_with_hand - 5, 0)
            last_idx_with_hand = len(frame_has_any_hand) -1 - frame_has_any_hand[::-1].index(True) # .index gives the idx in the reversed list !
            last_idx_matrix = min(last_idx_with_hand + 5, nb_frames - 1)
        except ValueError as _:
            first_idx_matrix = 0
            last_idx_matrix = nb_frames - 1
        landmarks_matrix = landmarks_matrix[first_idx_matrix:last_idx_matrix+1,:,:]

        return landmarks_matrix, issues_on_video

    @staticmethod
    def process_single_video(task:tuple):
        """Process one video: run extraction and save .npy; returns (video_name, issues, saved_flag)."""
        video_name, videos_dir, landmarks_dir = task
        video_path = str(videos_dir/video_name)

        video = cv2.VideoCapture(video_path)
        issues_on_video = issue_code("VideoNotOpen")
        npy_landmarks_saved = False
        
        if video.isOpened() :
            time_vdo = time()
            landmarks_matrix, issues_on_video = HollisticExtractor.extract_mp_landmarks_from_video(video=video)
            print(f"time for {video_name} with {int(video.get(cv2.CAP_PROP_FRAME_COUNT))} frames : {time()-time_vdo}\n")
            landmarks_name = Path(video_name).stem + ".npy"
            np.save(landmarks_dir/landmarks_name ,landmarks_matrix)
            npy_landmarks_saved = True
        return video_name, issues_on_video, npy_landmarks_saved


    def run(self):
        """Run batch extraction based on the split file and update iterations summary."""
        # Check if all videos in the input split_file have already been processed in the past : avoid useless computation
        if self.mp_iterations_summary.is_split_ended():
            print("FILE ALREADY DONE : exiting..")
            return

        if self.mp_iterations_summary.is_resume:
            self.mp_iterations_summary.save_new_status(start_time=dt.today())
            self.mp_iterations_summary.is_resume = False

        with open(self.config.split_file_path, 'r', encoding='utf-8', newline='') as split_csv:
            reader = csv.reader(split_csv)
            # Jump the header and previous computed lines
            reader = islice(reader, self.mp_iterations_summary.idx_start_row, None) # "None" means until the end of the file
            tasks = ((row[1], self.config.videos_dir, self.config.landmarks_dir) for row in reader)

            issues_on_batch = {}
            nb_videos_processed = 0

            # Start processing all videos in parallel
            with Pool(processes=self.config.extraction_workers, initializer=HollisticExtractor.init_worker) as pool:
                for video_name, issues_on_video, success in pool.imap(HollisticExtractor.process_single_video, tasks):

                    nb_videos_processed += 1
                    issues_on_batch[video_name] = issues_on_video
                    
                    if not success:
                        self.mp_iterations_summary.save_current_status(issues_on_batch=issues_on_batch, nb_files_processed=nb_videos_processed)
                        raise Exception(f"landmarks matrix for video : {video_name} could not be saved.")

                    if nb_videos_processed % 50 == 0:
                        self.mp_iterations_summary.save_current_status(nb_files_processed=nb_videos_processed, issues_on_batch=issues_on_batch)
                        issues_on_batch = {}

        self.mp_iterations_summary.save_last_status(nb_files_processed=nb_videos_processed, issues_on_batch=issues_on_batch)
