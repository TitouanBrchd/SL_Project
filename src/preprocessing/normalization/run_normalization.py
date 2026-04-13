from itertools import islice
import csv
import json
import argparse
from pathlib import Path
import numpy as np
from datetime import datetime as dt
from multiprocessing import Pool
from functools import partial
from preprocessing.normalization.per_frame_center_of_mass import center_and_scale_video_matrix

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# TODO vérifier si multithreading ne serait pas plus performant
# TODO enregistrer dans un autre dir

def init() -> dict:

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

def save_current_status(message:str, nb_files_procsesses:int, iterations_summary:dict, idx_first_row:int, start_date:dt):
    time_now = dt.today()

    print(f"\n\n{message} : row {idx_first_row + nb_files_procsesses}."
        f"    at {time_now.strftime(DATETIME_FORMAT)} while starting at {start_date.strftime(DATETIME_FORMAT)}.\n\n")
    
    iterations_summary["iterations"][-1]["current_row"] = idx_first_row + nb_files_procsesses

    with open(OUTPUT_SUMMARY_PATH, 'w') as ite_sum_file:
        json.dump(iterations_summary, ite_sum_file)


def process_single_npy(ref_landmarks:tuple[int], row):
    file_name = Path(row[1]).stem + ".npy"
    landmarks_matrix = np.load(INPUT_LANDMARKS_DIR/file_name)
    np.save(OUTPUT_LANDMARKS_DIR/file_name, center_and_scale_video_matrix(landmarks_matrix, ref_landkarks=ref_landmarks))


def run(iterations_summary:dict, ref_landmarks:tuple[int], workers:int):

    # Go where the last iteration ended
    last_iteration = iterations_summary["iterations"][-1]
    idx_first_row = last_iteration["current_row"]
    if "end_date" in last_iteration.keys():
        print("FILE ALREADY DONE : exiting..")
        return

    start_date = dt.today()

    # TODO vérifier que ce soit bien écrit
    partial_process_single_npy = partial(process_single_npy, ref_landmarks)

    with open(ALL_TABS_PATH, 'r', encoding='utf-8', newline='') as all_tabs_csv:
        reader = csv.reader(all_tabs_csv)

        # Jump the header and previous computed lines
        reader = islice(reader, idx_first_row - 1, None)

        nb_files_processes = 0
        with Pool(processes=workers) as pool:

            for _ in pool.imap(partial_process_single_npy, reader):

                nb_files_processes += 1
            
                if nb_files_processes % 50 == 0:
                    save_current_status(message="50 rows more have been computed", nb_files_procsesses=nb_files_processes, iterations_summary=iterations_summary, idx_first_row=idx_first_row, start_date=start_date)

    save_current_status(message="END", nb_files_procsesses=nb_files_processes, iterations_summary=iterations_summary, idx_first_row=idx_first_row, start_date=start_date)


def parse_arguments():
    arg_parser = argparse.ArgumentParser(
        description="Load holistic MediaPipe keypoints frome .npy files and add a per-frame center of mass normalization before saving them again."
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
    arg_parser.add_argument(
        "--ref_landmarks",
        help="Reference landmarks indices for normalization (e.g., 11,12,23,24)"
    )
    return arg_parser.parse_args()

def main():
    global DATASET_DIR, INPUT_LANDMARKS_DIR, OUTPUT_LANDMARKS_DIR, ALL_TABS_PATH, OUTPUT_SUMMARY_PATH

    args = parse_arguments()
    ref_landmarks = tuple(map(int, args.ref_landmarks.split(',')))

    DATASET_DIR = Path(args.dataset_dir_path)
    ALL_TABS_PATH = DATASET_DIR / "splits" / args.split_file_name
    INPUT_LANDMARKS_DIR = DATASET_DIR / "landmarks" / Path(args.split_file_name).stem
    OUTPUT_LANDMARKS_DIR = DATASET_DIR / "processed_landmarks" / Path(args.split_file_name).stem
    OUTPUT_LANDMARKS_DIR.mkdir(parents=False, exist_ok=True)
    OUTPUT_SUMMARY_PATH = DATASET_DIR / f"normalization_iterations_summary-{Path(args.split_file_name).stem}.json" # TODO : recherche du nom

    run(init(), ref_landmarks=ref_landmarks, workers=args.workers)


if __name__ == '__main__':
    main()
    