import argparse
from time import time

from preprocessing.mediapipe_inference.hollisticExtractor import HollisticExtractor
from preprocessing.normalization.landmarksNormalizer import LandmarksNormalizer
from preprocessing.tools.iterationsSummary import IterationsSummary
from preprocessing.tools.preprocessingConfig import PreprocessingConfig


def parse_arguments():
    """Parse and return command-line arguments."""
    arg_parser = argparse.ArgumentParser(
        description="Extract holistic MediaPipe landmarks and save them to .npy files. Add a normalization."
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
        "--extraction_workers",
        type=int,
        help="Number of workers for mediapipe extraction"
    )
    arg_parser.add_argument(
        "--normalization_workers",
        type=int,
        help="Number of workers for landmarks normalization"
    )
    arg_parser.add_argument(
        "--ref_landmarks",
        type=int,
        nargs='+',
        help="Reference landmarks indices for normalization (e.g., 11 12 for shoulders only). Default : all landmarks.",
        default=None
    )
    args = arg_parser.parse_args()
    if args.ref_landmarks is not None:
        args.ref_landmarks = tuple(args.ref_landmarks)
    else:
        args.ref_landmarks = slice(None)
    return args

def mediapipe_extraction(config:PreprocessingConfig):
    """Extract holistic MediaPipe landmarks from dataset."""
    mp_iterations_summary = IterationsSummary(output_summary_path=config.output_mp_summary_path,
                                              split_path=config.split_file_path,
                                              output_issues_log_path=config.output_mp_issues_log_path)
    mp_extractor = HollisticExtractor(config=config, mp_iterations_summary=mp_iterations_summary)

    print("START Mediapipe extraction :")
    mp_extractor.run()
    print("END Mediapipe extraction :")

def normalization(config:PreprocessingConfig):
    """Normalize extracted landmarks."""
    norm_iterations_summary = IterationsSummary(output_summary_path=config.output_norm_summary_path,
                                                split_path=config.split_file_path,
                                                output_issues_log_path=None)
    normalizer = LandmarksNormalizer(config=config,
                                     ref_landmarks=config.normalization_ref_landmarks,
                                     norm_iterations_summary=norm_iterations_summary)
    print("START normalization :")
    normalizer.run()
    print("END normalization :")


def main():
    """Main pipeline: extract landmarks and normalize them."""
    args = parse_arguments()
    
    config = PreprocessingConfig(
        dataset_dir_path=args.dataset_dir_path,
        split_file_name=args.split_file_name,
        extraction_workers=args.extraction_workers,
        normalization_workers=args.normalization_workers,
        normalization_ref_landmarks=args.ref_landmarks
    )

    start_time = time()
    mediapipe_extraction(config)
    print(f"Extraction ended in {(time() - start_time)/60} min")
    normalization(config)


if __name__ == "__main__":
    main()