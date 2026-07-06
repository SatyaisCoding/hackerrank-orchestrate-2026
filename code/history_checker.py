import os
import csv
from typing import Dict, List, Set, Tuple

class HistoryChecker:
    """
    Loads user_history.csv and manages lookups and risk flags merging logic.
    """
    def __init__(self, history_csv_path: str):
        self.history_map: Dict[str, Dict[str, str]] = {}
        if not os.path.exists(history_csv_path):
            raise FileNotFoundError(f"User history file not found at {history_csv_path}")
            
        with open(history_csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_id = row["user_id"].strip()
                self.history_map[user_id] = {
                    "history_flags": row["history_flags"].strip(),
                    "history_summary": row["history_summary"].strip()
                }

    def lookup_user(self, user_id: str) -> Tuple[str, str]:
        """
        Looks up history summary and flags. Returns a default if user_id is unknown.
        """
        user_id = user_id.strip()
        if user_id in self.history_map:
            return self.history_map[user_id]["history_summary"], self.history_map[user_id]["history_flags"]
        return "New user with no prior claim history", "none"

    def merge_risk_flags(self, user_id: str, vlm_flags: List[str]) -> str:
        """
        Computes the union of VLM-detected flags and user history flags.
        Sanitizes and formats the final risk_flags string.
        """
        _, history_flags_str = self.lookup_user(user_id)
        
        # Parse history flags
        hist_flags_set: Set[str] = set()
        if history_flags_str and history_flags_str.lower() != "none":
            hist_flags_set = {f.strip() for f in history_flags_str.split(";") if f.strip()}
            
        # Parse VLM flags
        vlm_flags_set: Set[str] = set()
        for f in vlm_flags:
            clean_f = f.strip()
            if clean_f and clean_f.lower() != "none":
                vlm_flags_set.add(clean_f)
                
        # Compute union
        combined_set = hist_flags_set.union(vlm_flags_set)
        
        # If both are empty or equal to 'none', return 'none'
        if not combined_set:
            return "none"
            
        # Deduplicate and sort for deterministic output ordering
        sorted_flags = sorted(list(combined_set))
        return ";".join(sorted_flags)
