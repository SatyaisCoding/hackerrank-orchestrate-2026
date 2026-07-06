import os
import csv
from typing import List, Dict

class EvidenceChecker:
    """
    Loads evidence_requirements.csv and compiles the checklist of relevant 
    rules for a specific claim object type (e.g. car, laptop, package).
    """
    def __init__(self, requirements_csv_path: str):
        self.requirements: List[Dict[str, str]] = []
        if not os.path.exists(requirements_csv_path):
            raise FileNotFoundError(f"Requirements file not found at {requirements_csv_path}")
            
        with open(requirements_csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.requirements.append({
                    "requirement_id": row["requirement_id"].strip(),
                    "claim_object": row["claim_object"].strip(),
                    "applies_to": row["applies_to"].strip(),
                    "minimum_image_evidence": row["minimum_image_evidence"].strip()
                })

    def get_checklist_block(self, claim_object: str) -> str:
        """
        Retrieves all requirements that apply to the current claim_object OR 'all'.
        Formats them into a readable block to be injected into the prompt.
        """
        filtered_reqs = []
        for req in self.requirements:
            obj = req["claim_object"].lower()
            if obj == "all" or obj == claim_object.lower():
                filtered_reqs.append(req)
                
        # Format as standard checklist text block
        lines = []
        for req in filtered_reqs:
            lines.append(f"{req['requirement_id']}:")
            lines.append(f"  Applies to: {req['applies_to']}")
            lines.append(f"  Standard: {req['minimum_image_evidence']}")
            lines.append("")  # empty spacer line
            
        return "\n".join(lines).strip()
