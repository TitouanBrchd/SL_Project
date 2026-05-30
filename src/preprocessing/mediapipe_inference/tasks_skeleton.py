import cv2
from pathlib import Path 
from itertools import islice
from csv import reader as csv_reader, writer as csv_writer
from json import load as json_load
from datetime import datetime as dt
from cv2 import VideoCapture, CAP_PROP_FRAME_COUNT, cvtColor, COLOR_BGR2RGB
from numpy import zeros as np_zeros, save as np_save, array as np_array, ndarray as np_ndarray, sqrt as np_sqrt

from mediapipe.tasks.python import vision as mp_vision, BaseOptions as mp_BaseOptions
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions
from mediapipe import Image as mp_Image, ImageFormat as mp_ImageFormat

""" This version integrates hands, pose and face landmarkers separatly and then tries to identify errors by mesuring distance between landmarkers.
    However, Google is supposed to release an unified model (holistic) which should will be more performant and accurate.

It gives us 545 points : 
    - Hand : 21 points (each)
    - Pose : 33 points but only 0 to 24 will be kept
    - Face Mesh : 478 points
    
"""
# TODO ajouter le nombre de points en dynamique (variable globale + fichiers config)

# TODO mettre tous les paths dans un fichier config (voire plusieurs pour les tests etc.)
class VideoNotOpen(Exception):
    """ Used when a problem occurs during the opening of a video with cv2.VideoCapture. """
    pass
class ImageNotRead(Exception):
    """ Used when a problem occurs during the opening of a frame in a video. """
    pass
class AFFICHER_FRAME(Exception):
    pass
class HandError(Exception):
    def __init__(self, debug_payload: dict | None = None):
        self.debug_payload = debug_payload or {}
        super().__init__("Hand side ambiguity")

DATASET_DIR = Path("/home/brochardtitouan/LS_project/data/ASL_Citizen")

TASKS_MODELS_DIR = Path("/home/brochardtitouan/LS_project/src/mediapipe/task_models")

VIDEOS_DIR = DATASET_DIR / "videos"

LANDMARKS_DIR = DATASET_DIR / "landmarks"
LANDMARKS_DIR.mkdir(parents=False, exist_ok=True)

ALL_TABS_PATH = DATASET_DIR / "splits" / "try.csv" 

OUTPUT_SUMMARY_PATH = DATASET_DIR / "mediapipe_iteration.json"

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'

def distance(X1:tuple[float|float], X2:tuple[float|float]):
    """Calculate Euclidean distance between two 2D points."""
    return np_sqrt((X1[0]- X2[0])**2 + (X1[1] - X2[1])**2)


def _to_pixel(xy: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    """Convert normalized coordinates (0-1) to pixel coordinates."""
    return int(xy[0] * width), int(xy[1] * height)


def _side_color(side: str) -> tuple[int, int, int]:
    """Return BGR color tuple: green for Left, red for Right."""
    return (0, 255, 0) if side == "Left" else (0, 0, 255)


def draw_hand_error_debug_points(image, debug_payload: dict):
    """Draw pose wrists + pred_i + final points using Left=green and Right=red."""
    h, w = image.shape[:2]

    pose = debug_payload.get("pose", {})
    overall = debug_payload.get("overall", [])

    # pose: left/right wrists from pose model
    for side in ("Left", "Right"):
        if side in pose:
            px = _to_pixel(pose[side], w, h)
            color = _side_color(side)
            cv2.circle(image, px, 8, color, 2)
            cv2.putText(image, f"pose_{side}", (px[0] + 8, px[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # pred_i: wrists predicted by hands with index i in overall
    for i, info in enumerate(overall):
        pred_side = info.get("predicted_side")
        final_side = info.get("final_side")
        wrist_xy = info.get("detected_wrist_xy")

        if wrist_xy is None or pred_side not in ("Left", "Right") or final_side not in ("Left", "Right"):
            continue

        wrist_px = _to_pixel(wrist_xy, w, h)
        pred_color = _side_color(pred_side)
        final_color = _side_color(final_side)

        cv2.circle(image, wrist_px, 5, pred_color, -1)
        cv2.putText(image, f"pred_{i}:{pred_side}", (wrist_px[0] + 8, wrist_px[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, pred_color, 1, cv2.LINE_AA)

        cv2.circle(image, wrist_px, 11, final_color, 2)
        cv2.putText(image, f"final_{i}:{final_side}", (wrist_px[0] + 8, wrist_px[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, final_color, 1, cv2.LINE_AA)

def concatenate_csv_files(out_path:Path, in_paths:list[Path]):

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
        
        print(f"A previous iteration has been launch on {dt.strptime(iterations_summary['start_date'], DATETIME_FORMAT)} and stopped at row number {iterations_summary['current_row']}.\n"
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


def init_models_config(use_hands: bool = True, use_pose: bool = True, use_face: bool = True) -> tuple[HandLandmarkerOptions | None, PoseLandmarkerOptions | None, FaceLandmarkerOptions | None]:
    """Initialize selected MediaPipe task options and return (hands, pose, face)."""

    options_hands, options_pose, options_face = None, None, None

    if use_hands:
        options_hands = HandLandmarkerOptions(
            base_options=mp_BaseOptions(model_asset_path=str(TASKS_MODELS_DIR / "hand_landmarker.task")),
            running_mode=mp_vision.RunningMode.VIDEO,   
            num_hands=2,
        )

    if use_pose:
        options_pose = PoseLandmarkerOptions(
            base_options=mp_BaseOptions(model_asset_path=str(TASKS_MODELS_DIR / "pose_landmarker_full.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
        )

    if use_face:
        options_face = FaceLandmarkerOptions(
            base_options=mp_BaseOptions(model_asset_path=str(TASKS_MODELS_DIR / "face_landmarker.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
        )

    return options_hands, options_pose, options_face

def extract_landmarks_from_frame(mp_image: mp_Image, timestamp_ms: int,
                                 hands_detector: HandLandmarker, pose_detector: PoseLandmarker, face_detector: FaceLandmarker) -> tuple[np_ndarray, list[str]]:

    issues_on_frame = []

    frame_landmarks_matrix = np_zeros((545,2))

    # Model inference
    hands_res = hands_detector.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)
    pose_res = pose_detector.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)
    face_res = face_detector.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)

    # Adding results into landmarks matrix
    # TODO vérifier que le dtype en float64 n'est pas trhands_res.hand_landmarksop gros
    
    if pose_res.pose_landmarks:
        pose_res_xy = np_array([(lm.x, lm.y) for lm in pose_res.pose_landmarks[0][:25]], dtype=frame_landmarks_matrix.dtype)

        # Used then for hands_pose
        left_wrist_xy = pose_res_xy[15]
        right_wrist_xy = pose_res_xy[16]
        nose_xy = pose_res_xy[0]

        # frame_landmarks_matrix[42:67] = pose_res_xy
    else:
        issues_on_frame.append("NoPoseLandmarks")
    
    if face_res.face_landmarks:
        face_res_xy = np_array([(lm.x, lm.y) for lm in face_res.face_landmarks[0]], dtype=frame_landmarks_matrix.dtype)
        # frame_landmarks_matrix[67:545] = face_res_xy

        # point 5 à moins de 1e-1 sinon problème
        if distance(X1=nose_xy, X2=face_res_xy[5]) > 1e-1:
            print(f"ERREUR NOSE : {distance(X1=nose_xy, X2=face_res_xy[5])}")
            raise AFFICHER_FRAME

    else:
        issues_on_frame.append("NoFaceLandmarks")
    
    if hands_res.hand_landmarks:

        hand_seen = {"Right": False, "Left": False}
        hand_slices = {"Right": slice(0, 21), "Left": slice(21, 42)}

        overall = []
        # hendedness is a list with a mediapipe.tasks.python.components.containers.category.Category inside
        for handedness, hand_landmarks in zip(hands_res.handedness, hands_res.hand_landmarks):
            predicted_side = handedness[0].category_name
            hand_res_xy = np_array([(lm.x, lm.y) for lm in hand_landmarks], dtype=frame_landmarks_matrix.dtype)
            wrist_xy = hand_res_xy[0]

            dist_right = distance(X1=right_wrist_xy, X2=wrist_xy)
            dist_left = distance(X1=left_wrist_xy, X2=wrist_xy)

            if dist_right > dist_left:
                inferred_side = "Left"
            else:
                inferred_side = "Right"
            
            if predicted_side != inferred_side:
                final_side = inferred_side
            else:
                final_side = predicted_side

            predicted_pose_wrist_xy = right_wrist_xy if predicted_side == "Right" else left_wrist_xy
            inferred_pose_wrist_xy = right_wrist_xy if inferred_side == "Right" else left_wrist_xy

            if hand_seen[final_side]:
                # TODO erreur, ça ne devrait pas être possible
                issues_on_frame.append("TwoSameHands")
                overall.append({
                    "predicted_side": predicted_side,
                    "inferred_side": inferred_side,
                    "final_side": final_side,
                    "left_distance": dist_left,
                    "right_distance": dist_right,
                    "detected_wrist_xy": (float(wrist_xy[0]), float(wrist_xy[1])),
                    "predicted_pose_wrist_xy": (float(predicted_pose_wrist_xy[0]), float(predicted_pose_wrist_xy[1])),
                    "inferred_pose_wrist_xy": (float(inferred_pose_wrist_xy[0]), float(inferred_pose_wrist_xy[1]))
                })
                print(f"ERREUR HAND : {overall}")
                raise HandError(
                    debug_payload={
                        "pose": {
                            "Left": (float(left_wrist_xy[0]), float(left_wrist_xy[1])),
                            "Right": (float(right_wrist_xy[0]), float(right_wrist_xy[1])),
                        },
                        "overall": overall,
                    }
                )
            else:
                frame_landmarks_matrix[hand_slices[final_side]] = hand_res_xy
                hand_seen[final_side] = True

            overall.append({
                "predicted_side": predicted_side,
                "inferred_side": inferred_side,
                "final_side": final_side,
                "left_distance": dist_left,
                "right_distance": dist_right,
                "detected_wrist_xy": (float(wrist_xy[0]), float(wrist_xy[1])),
                "predicted_pose_wrist_xy": (float(predicted_pose_wrist_xy[0]), float(predicted_pose_wrist_xy[1])),
                "inferred_pose_wrist_xy": (float(inferred_pose_wrist_xy[0]), float(inferred_pose_wrist_xy[1]))
            })
        for hand_name, is_seen in hand_seen.items():
            if not is_seen:
                issues_on_frame.append(f"No{hand_name}HandLandmarks")

    else:
        issues_on_frame += ["NoRightHandLandmarks", "NoLeftHandLandmarks"]


    return frame_landmarks_matrix, issues_on_frame



def extract_landmarks_from_video(video:VideoCapture) -> tuple[np_array, dict]:

    # Initialization
    nb_frames = int(video.get(CAP_PROP_FRAME_COUNT))

    landmarks_matrix = np_zeros((nb_frames, 545, 2))

    # TODO check si une complexite de 1 réduit bcp le ration qualité/performance du modèle ? Idem pour le refine_face_landamarks (pupilles).
    # TODO tester si z utile ou pas

    # Opening holistic mediapipe model
    options_hands, options_pose, options_face = init_models_config()

    with mp_vision.HandLandmarker.create_from_options(options_hands) as hands_detector, \
         mp_vision.PoseLandmarker.create_from_options(options_pose) as pose_detector, \
         mp_vision.FaceLandmarker.create_from_options(options_face) as face_detector:

        issues_on_video = {}

        for idx_frame in range(nb_frames):
            ret, image = video.read()
            # Tries if the frame has been correctly red
            if not ret:
                issues_on_video[idx_frame] = ["FrameNotOpen"]
            else:
                issues_on_video[idx_frame] = []

            mp_image = mp_Image(image_format=mp_ImageFormat.SRGB, data=cvtColor(image, COLOR_BGR2RGB))

            timestamp_ms = int(video.get(cv2.CAP_PROP_POS_MSEC))
            try:
                landmarks_matrix[idx_frame], issues_on_video[idx_frame] = extract_landmarks_from_frame(mp_image=mp_image, timestamp_ms=timestamp_ms,
                                                                                        hands_detector=hands_detector, pose_detector=pose_detector, face_detector=face_detector)
            except AFFICHER_FRAME:
                cv2.imshow("Frame", image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except HandError as hand_error:
                debug_image = image.copy()
                draw_hand_error_debug_points(debug_image, hand_error.debug_payload)
                cv2.imshow("HandError debug", debug_image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

    return landmarks_matrix, issues_on_video

def run(iterations_summary:dict):
    # Go where the last iteration ended
    last_iteration = iterations_summary["iterations"][-1]
    idx_first_row = last_iteration["current_row"]
    start_date = dt.today()

    with open(ALL_TABS_PATH, 'r', encoding='utf-8', newline='') as all_tabs_csv:
        reader = csv_reader(all_tabs_csv)

        # Jump the header and previous computed lines
        reader = islice(reader, idx_first_row, None)

        # Loop on each video
        for idx_row, row in enumerate(reader, start=idx_first_row):
            video_name = row[1]
            video = VideoCapture(str(VIDEOS_DIR / video_name))
            print(f"VIDEO NAME : {video_name} with {int(video.get(CAP_PROP_FRAME_COUNT))} FRAMES.")
            if video.isOpened() :
                keypoints_matrix, issues_on_video = extract_landmarks_from_video(video=video)
                iterations_summary["issues"][video_name] = issues_on_video
                landmarks_name = video_name[-4] + ".npy"
                np_save(LANDMARKS_DIR/landmarks_name ,keypoints_matrix)
            else:
                iterations_summary["issues"][video_name] = "video_not_open"
                continue

            if idx_row % 20 == 0:
                time = dt.today()
                print(f"2 rows more have been computed : row {idx_row}."
                    f"    at {time.strftime(DATETIME_FORMAT)} while starting at {start_date.strftime(DATETIME_FORMAT)}.")
                iterations_summary["iterations"].append({"start_date" : time.strftime(DATETIME_FORMAT), "current_row" : idx_row+1})

def main():
    iterations_summary = init()
    run(iterations_summary=iterations_summary)




if __name__ == "__main__":
    main()

