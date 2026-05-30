import json
import pandas as pd
import argparse
from pathlib import Path

def run(split_file_path:str, number_of_glosses:int = None):
    """Generate label mapping JSON from CSV split file with optional glosses limit."""
    lable_mapping_file_path = Path(split_file_path).stem + '_label_mapping.json'
    glosses = pd.read_csv(split_file_path, usecols=["Gloss"])["Gloss"]
    unique_glosses = glosses.unique()

    if number_of_glosses is not None:
        unique_glosses = glosses.value_counts().sort_values(ascending=False).head(number_of_glosses).index.tolist()
        print(glosses.value_counts().sort_values(ascending=False).head(number_of_glosses))
        lable_mapping_file_path = Path(lable_mapping_file_path).stem + f'_{number_of_glosses}.json'
    
    gloss_list = sorted(unique_glosses)
    label_mapping = {gloss: i for i,gloss in enumerate(gloss_list)}
    
    with open(lable_mapping_file_path, 'w') as label_mapping_json:
        json.dump(label_mapping, label_mapping_json, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate label mapping from CSV split file")
    parser.add_argument("--split_file_path", type=str, help="Path to the CSV split file")
    parser.add_argument("--number_of_glosses", type=int, default=None, help="Maximum number of glosses to include")
    args = parser.parse_args()

    run(args.split_file_path, args.number_of_glosses)