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
    
    def __init__(self, output_summary_path: Path, split_path: Path, output_issues_log_path: Path | None = None) -> None:
        """Initialize iteration tracker. Loads existing summary if it exists, otherwise creates new one."""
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
                    {"start_time" : dt.today().strftime(DATETIME_FORMAT), "start_row": 1, "current_row" : 1} # current row taking into account the header
                ]}        
    @property
    def last_iteration(self) -> dict[str, Any]:
        """Return the most recent iteration from the summary."""
        return self.iterations_summary["iterations"][-1]
    @property
    def idx_start_row(self) -> int:
        """Return the starting row index of the current iteration."""
        return self.last_iteration["start_row"]



    def save_status(self, iteration: dict[str, Any], issues_on_batch: dict[str, Any] | None = None, append: bool = False) -> None:
        """Save or update iteration status to JSON and optionally log issues."""
        if append: 
            self.iterations_summary["iterations"].append(iteration)
        else:
            self.iterations_summary["iterations"][-1] = iteration

        with open(self.output_summary_path, 'w') as f:
            json.dump(self.iterations_summary, f)

        if self.output_issues_log_path is not None:
            with open(self.output_issues_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(issues_on_batch) + '\n')

    def save_current_status(self, nb_files_processed: int, issues_on_batch: dict[str, Any] | None = None) -> None:
        """Update current iteration status without creating a new iteration."""
        iteration = self.last_iteration
        iteration["current_row"] = iteration["start_row"] + nb_files_processed
        self.save_status(iteration=iteration, issues_on_batch=issues_on_batch, append=False)
    
    def save_new_status(self, start_time: dt) -> None:
        """Create and save a new iteration after resuming from a pause."""
        iteration = {"start_time" : start_time.strftime(DATETIME_FORMAT), "start_row" : self.last_iteration["current_row"], "current_row" : self.last_iteration["current_row"]}
        self.save_status(iteration=iteration, issues_on_batch={}, append=True)

    def save_last_status(self, nb_files_processed: int, issues_on_batch: dict[str, Any] | None = None) -> None:
        """Mark iteration as complete with end timestamp."""
        iteration = self.last_iteration
        iteration["current_row"] = iteration["start_row"] + nb_files_processed
        iteration["end_time"] = dt.today().strftime(DATETIME_FORMAT)
        self.save_status(iteration=iteration, issues_on_batch=issues_on_batch, append=False)
    
    def is_split_ended(self) -> bool:
        """Check if processing has ended for this split."""
        return "end_time" in self.last_iteration.keys()
    
    def is_first_iteration(self) -> bool:
        """Check if this is the first iteration."""
        return len(self.iterations_summary["iterations"]) == 1