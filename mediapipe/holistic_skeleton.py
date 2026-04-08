import pathlib
from argparse import ArgumentParser as parser
from time import time
from itertools import islice
from csv import reader as csv_reader, writer as csv_writer
from json import load as json_load, dump as json_dump
from datetime import datetime as dt
from cv2 import VideoCapture, CAP_PROP_FRAME_COUNT, cvtColor, COLOR_BGR2RGB
from numpy import zeros as np_zeros, save as np_save, array as np_array

from mediapipe import solutions as mp_solutions

""" This version integrates the mediapipe.solutions.holistic which is an all in one way to extract all keypoints without dealing with models. 

It gives us 543 points : 
    - Pose : 33 points
    - Hand : 21 points (each)
    - Face Mesh : 468 points


"""


class VideoNotOpen(Exception):
    """ Used when a problem occurs during the opening of a video with cv2.VideoCapture. """
    pass
class ImageNotRead(Exception):
    """ Used when a problem occurs during the opening of a frame in a video. """
    pass

# DATASET_DIR = pathlib.Path("/home/brochardtitouan/LS_project/data/ASL_Citizen")

# VIDEOS_DIR = DATASET_DIR / "videos"

# LANDMARKS_DIR = DATASET_DIR / "landmarks"
# LANDMARKS_DIR.mkdir(parents=False, exist_ok=True)

# ALL_TABS_PATH = DATASET_DIR / "splits" / "all.csv" 
# ALL_TABS_PATH = DATASET_DIR / "splits" / "HUG.csv" 

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'

mp_holistic = mp_solutions.holistic


def concatenate_csv_files(out_path:pathlib.Path, in_paths:list[pathlib.Path]):

    # Open the output file with a csv.writer
    with open(out_path, 'w', encoding='utf-8', newline='') as all_tabs_csv:
        writer_all_tabs = csv_writer(all_tabs_csv)

        # For every csv file to be concatenated, open it a csv.reader
        for i,tab_path in enumerate(in_paths):
            with open(tab_path, 'r', encoding='utf-8', newline='') as tab_csv:
                reader_tab = csv_reader(tab_csv)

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
            iterations_summary = json_load(ite_sum_file)
        
        print(f"A previous iteration has been launch on {dt.strptime(iterations_summary['iterations'][-1]['start_date'], DATETIME_FORMAT)} and stopped at row number {iterations_summary['iterations'][-1]['current_row']}.\n"
              f"It will start again at the next row.")
    else :
        print("No previous iteration, starting from the beginning.")
        iterations_summary = {
            "csv_file" : str(ALL_TABS_PATH),
            "iterations" : [
                {"start_date" : dt.today().strftime(DATETIME_FORMAT), "current_row" : 2} # current row taking into account the header
            ],
            "issues" : {}}
    
    return iterations_summary


def extract_mp_keypoints_from_video(video:VideoCapture) -> tuple[np_array, dict]:

    # Initialization
    nb_frames = int(video.get(CAP_PROP_FRAME_COUNT))
    landmarks_matrix = np_zeros((nb_frames, 535, 2))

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
                results = holistic.process(cvtColor(image, COLOR_BGR2RGB))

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

def run(iterations_summary:dict):

    # Go where the last iteration ended
    last_iteration = iterations_summary["iterations"][-1]
    idx_first_row = last_iteration["current_row"]
    if "end_date" in last_iteration.keys():
        print("FILE ALREADY DONE : exiting..")
        return

    start_date = dt.today()

    with open(ALL_TABS_PATH, 'r', encoding='utf-8', newline='') as all_tabs_csv:
        reader = csv_reader(all_tabs_csv)

        # Jump the header and previous computed lines
        reader = islice(reader, idx_first_row, None)

        # Loop on each video
        for idx_row, row in enumerate(reader, start=idx_first_row):
            video_name = row[1]
            video = VideoCapture(VIDEOS_DIR / video_name)

            if video.isOpened() :
                time_vdo = time()
                keypoints_matrix, issues_on_video = extract_mp_keypoints_from_video(video=video)
                print(f"time for a video with {int(video.get(CAP_PROP_FRAME_COUNT))} frames : {time()-time_vdo}")
                iterations_summary["issues"][video_name] = issues_on_video
                landmarks_name = video_name[:-4] + ".npy"
                print(landmarks_name)
                np_save(LANDMARKS_DIR/landmarks_name ,keypoints_matrix)
            else:
                iterations_summary["issues"][video_name] = "video_not_open"
                continue

            if idx_row % 50 == 0:
                time_now = dt.today()
                print(f"50 rows more have been computed : row {idx_row}."
                    f"    at {time_now.strftime(DATETIME_FORMAT)} while starting at {start_date.strftime(DATETIME_FORMAT)}.")
                iterations_summary["iterations"].append({"start_date" : time_now.strftime(DATETIME_FORMAT), "current_row" : idx_row+1})
                with open(OUTPUT_SUMMARY_PATH, 'w') as ite_sum_file:
                    json_dump(iterations_summary, ite_sum_file)

        time_now = dt.today()
        print(f"END : row {idx_row}."
            f"    at {time_now.strftime(DATETIME_FORMAT)} while starting at {start_date.strftime(DATETIME_FORMAT)}.")
        iterations_summary["iterations"].append({"start_date" : start_date.strftime(DATETIME_FORMAT), "current_row" : idx_row+1, "end_date" : time_now.strftime(DATETIME_FORMAT)})
        with open(OUTPUT_SUMMARY_PATH, 'w') as ite_sum_file:
            json_dump(iterations_summary, ite_sum_file)

def parse_arguments():
    arg_parser = parser(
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
    
    return arg_parser.parse_args()

def main():
    global DATASET_DIR, VIDEOS_DIR, LANDMARKS_DIR, ALL_TABS_PATH, OUTPUT_SUMMARY_PATH

    args = parse_arguments()

    DATASET_DIR = pathlib.Path(args.dataset_dir_path)
    VIDEOS_DIR = DATASET_DIR / "videos"
    LANDMARKS_DIR = DATASET_DIR / "landmarks"
    LANDMARKS_DIR.mkdir(parents=False, exist_ok=True)
    ALL_TABS_PATH = DATASET_DIR / "splits" / args.split_file_name
    OUTPUT_SUMMARY_PATH = DATASET_DIR / f"mediapipe_iterations_summary-{args.split_file_name[:-4]}-.json" # TODO : recherche du nom


    run(init())


if __name__ == "__main__":
    main()