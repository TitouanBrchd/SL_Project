from pathlib import Path
import json
from datetime import datetime as dt
from typing import Any

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'

class IterationsSummary():
    output_summary_path: Path
    split_path: Path
    output_issues_log_path: Path | None = None
    iterations_summary: dict[str, Any]
    is_resume : bool
    
    def __init__(self, output_summary_path: Path, split_path: Path, output_issues_log_path: Path | None = None):
        self.output_summary_path = Path(output_summary_path)
        self.split_path = Path(split_path)
        self.output_issues_log_path = Path(output_issues_log_path) if output_issues_log_path is not None else None
        self.is_resume = self.output_summary_path.exists()
        
        if self.is_resume:
            with open(self.output_summary_path) as ite_sum_file:
                self.iterations_summary = json.load(ite_sum_file)
        else:
            self.iterations_summary = {
                "csv_file" : str(self.split_path),
                "iterations" : [
                    {"start_time" : dt.today().strftime(DATETIME_FORMAT), "current_row" : 2} # current row taking into account the header
                ]}        
    @property
    def last_iteration(self):
        return self.iterations_summary["iterations"][-1]
    @property
    def idx_first_row(self):
        return self.last_iteration["current_row"]
    


    def save_status(self, iteration: dict, issues_on_batch:dict = None, append: bool = False):
                
        if append: 
            self.iterations_summary["iterations"].append(iteration)
        else:
            self.iterations_summary["iterations"][-1] = iteration

        with open(self.output_summary_path, 'w') as f:
            json.dump(self.iterations_summary, f)

        if self.output_issues_log_path is not None:
            with open(self.output_issues_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(issues_on_batch) + '\n')

    # TODO vérifier que start_time n'est pas bêtement dans iterations summary
    def save_current_status(self, nb_files_processes: int, issues_on_batch: dict = None):
        iteration = {"start_time" : self.last_iteration["start_time"], "current_row" : self.idx_first_row + nb_files_processes}
        self.save_status(iteration=iteration, issues_on_batch=issues_on_batch, append=False)
    
    def save_new_status(self, nb_files_processes: int, start_time: dt, issues_on_batch: dict = None):
        iteration = {"start_time" : start_time.strftime(DATETIME_FORMAT), "current_row" : self.idx_first_row + nb_files_processes}
        self.save_status(iteration=iteration, issues_on_batch=issues_on_batch, append=True)

    def save_last_status(self, nb_files_processes: int, issues_on_batch: dict = None):
        iteration = {"start_time" : self.last_iteration["start_time"], "current_row" : self.idx_first_row + nb_files_processes, "end_time":dt.today().strftime(DATETIME_FORMAT)}
        self.save_status(iteration=iteration, issues_on_batch=issues_on_batch, append=False)
    
    def is_split_ended(self):
        return "end_time" in self.last_iteration.keys()
    
    def is_first_iteration(self):
        return len(self.iterations_summary["iterations"]) == 1