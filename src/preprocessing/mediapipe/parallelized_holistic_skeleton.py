from pathlib import Path
import argparse
import time
import csv
import json
from itertools import islice
from datetime import datetime as dt

import cv2
import numpy as np
import mediapipe as mp

from multiprocessing import Pool

from issue_codes import issue_code

""" This version integrates the mediapipe.solutions.holistic which is an all in one way to extract all keypoints without dealing with models. 

It gives us 535 points : 
    - Pose : 25 points
    - Hand : 21 points (each)
    - Face Mesh : 468 points


"""

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'


def concatenate_csv_files(out_path:Path, in_paths:list[Path]):

    # Open the output file with a csv.writer
    with open(out_path, 'w', encoding='utf-8', newline='') as all_tabs_csv:
        writer_all_tabs = csv.writer(all_tabs_csv)

        # For every csv file to be concatenated, open it a csv.reader
        for i,tab_path in enumerate(in_paths):
            with open(tab_path, 'r', encoding='utf-8', newline='') as tab_csv:
                reader_tab = csv.reader(tab_csv)

                # Add the header only for the first file, otherwise go to the next line
                header = next(reader_tab)
                if i == 0:
                    writer_all_tabs.writerow(header)
                
                # Add all rows in the overall table
                writer_all_tabs.writerows(reader_tab)


def init() -> dict:
    # PART 0 - Concatenate all splits csv in one "all.csv" if it does not have been done.
    if not ALL_TABS_PATH.exists():

        print("Overall csv file does not exist yet, starting concatenating all csv files... ")

        TRAIN_TAB_PATH = DATASET_DIR / "splits" / "train.csv" 
        TEST_TAB_PATH = DATASET_DIR / "splits" / "test.csv" 
        VAL_TAB_PATH = DATASET_DIR / "splits" / "val.csv" 

        TABS_PATHS = [TRAIN_TAB_PATH, TEST_TAB_PATH, VAL_TAB_PATH]

        concatenate_csv_files(out_path=ALL_TABS_PATH, in_paths=TABS_PATHS)

        print(f"Overall csv file has been created and saved at {ALL_TABS_PATH} ")
    else : 
        print("Overall csv file already exist.")

    # PART 1 - Previous iterations check

    if OUTPUT_SUMMARY_PATH.exists():
        with open(OUTPUT_SUMMARY_PATH) as ite_sum_file:
            iterations_summary = json.load(ite_sum_file)
        
        print(f"A previous iteration has been launch on {dt.strptime(iterations_summary['iterations'][-1]['start_date'], DATETIME_FORMAT)} and stopped at row number {iterations_summary['iterations'][-1]['current_row']}.\n"
              f"It will start again at the next row.")
    else :
        print("No previous iteration, starting from the beginning.")
        iterations_summary = {
            "csv_file" : str(ALL_TABS_PATH),
            "iterations" : [
                {"start_date" : dt.today().strftime(DATETIME_FORMAT), "current_row" : 2} # current row taking into account the header
            ]}
    
    return iterations_summary


def process_mp_results(results):
    frame_landmark_matrix = np.zeros((535, 2))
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
    else:
        frame_issues.append(issue_code("NoRightHandLandmarks"))

    if results.left_hand_landmarks:
        for i,landmark in enumerate(results.left_hand_landmarks.landmark):
            frame_landmark_matrix[36 + i, 0] = landmark.x
            frame_landmark_matrix[36 + i, 1] = landmark.y                
    else:
        frame_issues.append(issue_code("NoLeftHandLandmarks"))

    if results.face_landmarks:
        for i,landmark in enumerate(results.face_landmarks.landmark):
            frame_landmark_matrix[57 + i, 0] = landmark.x
            frame_landmark_matrix[57 + i, 1] = landmark.y             
    else:
        frame_issues.append(issue_code("NoFaceLandmarks"))

    return frame_landmark_matrix, frame_issues

def extract_mp_keypoints_from_video(video:cv2.VideoCapture) -> tuple[np.array, dict]:

    mp_holistic = mp.solutions.holistic

    # Initialization
    nb_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    landmarks_matrix = np.zeros((nb_frames, 535, 2))

    # Opening holistic mediapipe model
    with mp_holistic.Holistic(static_image_mode=False, model_complexity=2, refine_face_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        
        issues_on_video = {}

        for idx_frame in range(nb_frames):
            ret, image = video.read()

            # Tries if the frame has been correctly red
            if not ret:
                issues_on_video[idx_frame] = ["FrameNotOpen"]
            else:
                issues_on_video[idx_frame] = []

                # Launch model inference on the RGB frame
                results = holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                # Save all landmarks in the landmarks matrix
                if results.pose_landmarks:
                    # Skip the points bellow the waist
                    for i in range(25):
                        landmarks_matrix[idx_frame, i, 0] = results.pose_landmarks.landmark[i].x
                        landmarks_matrix[idx_frame, i, 1] = results.pose_landmarks.landmark[i].y
                else:
                    issues_on_video[idx_frame].append("NoPoseLandmarks")

                if results.right_hand_landmarks:
                    for i,landmark in enumerate(results.right_hand_landmarks.landmark):
                        landmarks_matrix[idx_frame, 25 + i, 0] = landmark.x
                        landmarks_matrix[idx_frame, 25 + i, 1] = landmark.y
                else:
                    issues_on_video[idx_frame].append("NoRightHandLandmarks")

                if results.left_hand_landmarks:
                    for i,landmark in enumerate(results.left_hand_landmarks.landmark):
                        landmarks_matrix[idx_frame, 36 + i, 0] = landmark.x
                        landmarks_matrix[idx_frame, 36 + i, 1] = landmark.y                
                else:
                    issues_on_video[idx_frame].append("NoLeftHandLandmarks")

                if results.face_landmarks:
                    for i,landmark in enumerate(results.face_landmarks.landmark):
                        landmarks_matrix[idx_frame, 57 + i, 0] = landmark.x
                        landmarks_matrix[idx_frame, 57 + i, 1] = landmark.y             
                else:
                    issues_on_video[idx_frame].append("NoFaceLandmarks")

    return landmarks_matrix, issues_on_video

def process_single_video(row):
    video_name = row[1]
    video = cv2.VideoCapture(VIDEOS_DIR / video_name)
    issues_on_video = [issue_code("VideoNotOpen")]
    npy_landmarks_saved = False

    if video.isOpened() :
        time_vdo = time.time()
        keypoints_matrix, issues_on_video = extract_mp_keypoints_from_video(video=video)
        print(f"time for {video_name} with {int(video.get(cv2.CAP_PROP_FRAME_COUNT))} frames : {time.time()-time_vdo}\n")
        landmarks_name = Path(video_name).stem + ".npy"
        np.save(LANDMARKS_DIR/landmarks_name ,keypoints_matrix)
        npy_landmarks_saved = True
    
    return video_name, issues_on_video, npy_landmarks_saved

def save_current_status(message:str, nb_videos_processes:int, iterations_summary:dict, idx_first_row:int, start_date:dt, issues_on_batch:dict):
    time_now = dt.today()

    print(f"\n\n{message} : row {idx_first_row + nb_videos_processes}."
        f"    at {time_now.strftime(DATETIME_FORMAT)} while starting at {start_date.strftime(DATETIME_FORMAT)}.\n\n")
    
    iterations_summary["iterations"][-1]["current_row"] = idx_first_row + nb_videos_processes

    with open(OUTPUT_SUMMARY_PATH, 'w') as ite_sum_file:
        json.dump(iterations_summary, ite_sum_file)

    with open(ISSUES_LOG_PATH, 'a', encoding='utf-8') as issues_file:
            issues_file.write(json.dumps(issues_on_batch) + '\n')


def run(iterations_summary:dict, workers:int):

    # Go where the last iteration ended
    last_iteration = iterations_summary["iterations"][-1]
    idx_first_row = last_iteration["current_row"]
    if "end_date" in last_iteration.keys():
        print("FILE ALREADY DONE : exiting..")
        return

    start_date = dt.today()

    with open(ALL_TABS_PATH, 'r', encoding='utf-8', newline='') as all_tabs_csv:
        reader = csv.reader(all_tabs_csv)

        # Jump the header and previous computed lines
        reader = islice(reader, idx_first_row - 1, None)

        issues_on_batch = {}
        nb_videos_processes = 0
        with Pool(processes=workers) as pool:

            for video_name, issues_on_video, success in pool.imap(process_single_video, reader):

                nb_videos_processes += 1
                issues_on_batch[video_name] = issues_on_video
                
                if not success:
                    save_current_status(message=f"No landmarks saved with the video : {video_name}", nb_videos_processes=nb_videos_processes, iterations_summary=iterations_summary, idx_first_row=idx_first_row, start_date=start_date, issues_on_batch=issues_on_batch)
                    issues_on_batch = {}

                if nb_videos_processes % 50 == 0:
                    save_current_status(message="50 rows more have been computed", nb_videos_processes=nb_videos_processes, iterations_summary=iterations_summary, idx_first_row=idx_first_row, start_date=start_date, issues_on_batch=issues_on_batch)
                    issues_on_batch = {}

    save_current_status(message="END", nb_videos_processes=nb_videos_processes, iterations_summary=iterations_summary, idx_first_row=idx_first_row, start_date=start_date, issues_on_batch=issues_on_batch)



def parse_arguments():
    arg_parser = argparse.ArgumentParser(
        description="Extract holistic MediaPipe keypoints and save them to .npy files."
    )
    arg_parser.add_argument(
        "--dataset-dir-path",
        help="Path to the dataset root directory.",
    )
    arg_parser.add_argument(
        "--split-file-name",
        help="Path to the split CSV file to process.",
    )
    arg_parser.add_argument(
        "--workers",
        type=int,
        help="Number of workers for parallelisation"
    )
    
    return arg_parser.parse_args()

def main():
    global DATASET_DIR, VIDEOS_DIR, LANDMARKS_DIR, ALL_TABS_PATH, OUTPUT_SUMMARY_PATH, ISSUES_LOG_PATH

    args = parse_arguments()

    DATASET_DIR = Path(args.dataset_dir_path)
    VIDEOS_DIR = DATASET_DIR / "videos"
    ALL_TABS_PATH = DATASET_DIR / "splits" / args.split_file_name
    LANDMARKS_DIR = DATASET_DIR / "landmarks" / Path(args.split_file_name).stem
    LANDMARKS_DIR.mkdir(parents=False, exist_ok=True)
    OUTPUT_SUMMARY_PATH = DATASET_DIR / f"mediapipe_iterations_summary-{Path(args.split_file_name).stem}.json" # TODO : recherche du nom
    ISSUES_LOG_PATH = DATASET_DIR / f"mediapipe_issues-{Path(args.split_file_name).stem}.jsonl"

    run(init(), workers=args.workers)


if __name__ == "__main__":
    main()