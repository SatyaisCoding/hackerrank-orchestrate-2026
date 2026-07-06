import os
import sys
import csv
import json
import re
import argparse
import time
from typing import List, Dict, Any

from vlm_client import VLMClient
from evidence_checker import EvidenceChecker
from history_checker import HistoryChecker
from prompt import PromptBuilder

# Allowed lists for validation and standardization
ALLOWED_STATUS = {"supported", "contradicted", "not_enough_information"}
ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}
ALLOWED_ISSUES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"
}
ALLOWED_PARTS = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"
    },
    "package": {
        "box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"
    }
}

def clean_json_text(text: str) -> str:
    """Strips markdown code fences (e.g. ```json ... ```) from VLM output."""
    # Find anything inside ```json ... ``` or ``` ... ```
    match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

def process_row(row: Dict[str, str], 
                history_checker: HistoryChecker, 
                evidence_checker: EvidenceChecker, 
                vlm_client: VLMClient,
                dataset_dir: str) -> Dict[str, Any]:
    """Processes a single claim row through the VLM pipeline."""
    user_id = row["user_id"].strip()
    image_paths_str = row["image_paths"].strip()
    user_claim = row["user_claim"].strip()
    claim_object = row["claim_object"].strip().lower()

    # 1. Parse and validate image paths
    raw_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    valid_local_paths = []
    image_ids = []
    
    for rp in raw_paths:
        # Check if the path is relative and resolve it
        full_path = rp
        if not os.path.isabs(rp):
            # Try to resolve relative to dataset_dir or current directory
            possible_paths = [
                os.path.abspath(rp),
                os.path.abspath(os.path.join(dataset_dir, rp)),
                os.path.abspath(os.path.join(os.path.dirname(dataset_dir), rp))
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    full_path = p
                    break
        
        valid_local_paths.append(full_path)
        # Extract filename without extension as image_id
        img_filename = os.path.basename(full_path)
        img_id, _ = os.path.splitext(img_filename)
        image_ids.append(img_id)

    image_id_list = ";".join(image_ids) if image_ids else "none"

    # Fallback if no images are present at all
    if not valid_local_paths:
        final_risks = history_checker.merge_risk_flags(user_id, ["manual_review_required"])
        return {
            "user_id": user_id,
            "image_paths": image_paths_str,
            "user_claim": user_claim,
            "claim_object": claim_object,
            "evidence_standard_met": "false",
            "evidence_standard_met_reason": "No image evidence submitted or found.",
            "risk_flags": final_risks,
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": "No images provided to evaluate the claim.",
            "supporting_image_ids": "none",
            "valid_image": "false",
            "severity": "unknown"
        }

    # 2. Resolve User History
    history_summary, history_flags = history_checker.lookup_user(user_id)

    # 3. Resolve Evidence Requirements Checklist (filtered by object type)
    requirements_block = evidence_checker.get_checklist_block(claim_object)

    # 4. Construct Prompts
    system_prompt = PromptBuilder.build_system_prompt()
    user_prompt = PromptBuilder.build_user_prompt(
        claim_object=claim_object,
        user_claim=user_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        evidence_requirements_block=requirements_block,
        image_id_list=image_id_list
    )

    # 5. Call VLM
    raw_vlm_output = ""
    parsed_json = {}
    try:
        raw_vlm_output = vlm_client.call(system_prompt, user_prompt, valid_local_paths)
        clean_output = clean_json_text(raw_vlm_output)
        parsed_json = json.loads(clean_output)
    except Exception as e:
        print(f"Error calling VLM or parsing JSON for user {user_id}: {e}", file=sys.stderr)
        print(f"Raw output was: {raw_vlm_output}", file=sys.stderr)
        # Safe deterministic fallback
        final_risks = history_checker.merge_risk_flags(user_id, ["manual_review_required"])
        return {
            "user_id": user_id,
            "image_paths": image_paths_str,
            "user_claim": user_claim,
            "claim_object": claim_object,
            "evidence_standard_met": "false",
            "evidence_standard_met_reason": "System error or VLM parsing failure.",
            "risk_flags": final_risks,
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"Verification failed due to system error: {str(e)}",
            "supporting_image_ids": "none",
            "valid_image": "false",
            "severity": "unknown"
        }

    # 6. Post-Process and Validate Allowed Values
    
    # Standardize evidence_standard_met
    ev_met = parsed_json.get("evidence_standard_met")
    ev_met_str = "true" if str(ev_met).lower() in ["true", "1"] else "false"

    # Standardize valid_image
    v_img = parsed_json.get("valid_image")
    v_img_str = "true" if str(v_img).lower() in ["true", "1"] else "false"

    # Standardize claim_status
    status = str(parsed_json.get("claim_status", "not_enough_information")).strip().lower()
    if status not in ALLOWED_STATUS:
        status = "not_enough_information"

    # Standardize issue_type
    issue = str(parsed_json.get("issue_type", "unknown")).strip().lower()
    if issue not in ALLOWED_ISSUES:
        issue = "unknown"

    # Standardize object_part (check allowed values for this specific object class)
    part = str(parsed_json.get("object_part", "unknown")).strip().lower()
    allowed_parts = ALLOWED_PARTS.get(claim_object, {"unknown"})
    if part not in allowed_parts:
        part = "unknown"

    # Standardize severity
    severity = str(parsed_json.get("severity", "unknown")).strip().lower()
    if severity not in ALLOWED_SEVERITY:
        severity = "unknown"

    # Merge risk flags (union of VLM detected flags and CSV history flags)
    vlm_risks = parsed_json.get("risk_flags", [])
    if isinstance(vlm_risks, str):
        vlm_risks = [f.strip() for f in vlm_risks.split(";") if f.strip()]
    elif not isinstance(vlm_risks, list):
        vlm_risks = []
    
    final_risks = history_checker.merge_risk_flags(user_id, vlm_risks)

    # Standardize supporting_image_ids
    sup_ids = parsed_json.get("supporting_image_ids", [])
    if isinstance(sup_ids, str):
        sup_ids = [i.strip() for i in sup_ids.split(";") if i.strip()]
    elif not isinstance(sup_ids, list):
        sup_ids = []
    
    # Filter out empty, nones, and clean
    cleaned_sup_ids = []
    for sid in sup_ids:
        clean_sid = sid.strip()
        if clean_sid and clean_sid.lower() != "none":
            # Strip extension if any
            name, _ = os.path.splitext(clean_sid)
            cleaned_sup_ids.append(name)
            
    # Clean list or "none"
    supporting_image_ids_str = ";".join(cleaned_sup_ids) if cleaned_sup_ids else "none"

    # Assemble output row dictionary
    return {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": ev_met_str,
        "evidence_standard_met_reason": str(parsed_json.get("evidence_standard_met_reason", "")).strip(),
        "risk_flags": final_risks,
        "issue_type": issue,
        "object_part": part,
        "claim_status": status,
        "claim_status_justification": str(parsed_json.get("claim_status_justification", "")).strip(),
        "supporting_image_ids": supporting_image_ids_str,
        "valid_image": v_img_str,
        "severity": severity
    }

def verify_output_csv(file_path: str) -> bool:
    """Verifies that an output CSV matches the required columns and format rules."""
    required_cols = [
        "user_id", "image_paths", "user_claim", "claim_object", "evidence_standard_met",
        "evidence_standard_met_reason", "risk_flags", "issue_type", "object_part",
        "claim_status", "claim_status_justification", "supporting_image_ids", "valid_image", "severity"
    ]
    
    if not os.path.exists(file_path):
        print(f"Error: Verification failed. File {file_path} does not exist.", file=sys.stderr)
        return False
        
    try:
        with open(file_path, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            
            # Check header existence and ordering
            if not header:
                print("Error: CSV file is empty.", file=sys.stderr)
                return False
            if header != required_cols:
                print(f"Error: Header columns mismatch.\nExpected: {required_cols}\nFound: {header}", file=sys.stderr)
                return False
                
            row_idx = 1
            for row in reader:
                row_idx += 1
                if len(row) != len(required_cols):
                    print(f"Error: Row {row_idx} has {len(row)} columns (expected {len(required_cols)}).", file=sys.stderr)
                    return False
                    
                # Extract values for value checking
                data = dict(zip(required_cols, row))
                
                # Check claim_status
                if data["claim_status"] not in ALLOWED_STATUS:
                    print(f"Error: Row {row_idx} has invalid claim_status '{data['claim_status']}'.", file=sys.stderr)
                    return False
                    
                # Check issue_type
                if data["issue_type"] not in ALLOWED_ISSUES:
                    print(f"Error: Row {row_idx} has invalid issue_type '{data['issue_type']}'.", file=sys.stderr)
                    return False
                    
                # Check object_part
                obj = data["claim_object"].lower()
                part = data["object_part"]
                allowed_parts = ALLOWED_PARTS.get(obj, {"unknown"})
                if part not in allowed_parts:
                    print(f"Error: Row {row_idx} has invalid object_part '{part}' for object '{obj}'.", file=sys.stderr)
                    return False
                    
                # Check severity
                if data["severity"] not in ALLOWED_SEVERITY:
                    print(f"Error: Row {row_idx} has invalid severity '{data['severity']}'.", file=sys.stderr)
                    return False
                    
                # Check boolean formats
                if data["evidence_standard_met"] not in ["true", "false"]:
                    print(f"Error: Row {row_idx} has invalid evidence_standard_met '{data['evidence_standard_met']}' (must be 'true' or 'false').", file=sys.stderr)
                    return False
                if data["valid_image"] not in ["true", "false"]:
                    print(f"Error: Row {row_idx} has invalid valid_image '{data['valid_image']}' (must be 'true' or 'false').", file=sys.stderr)
                    return False
                    
            print(f"Success: CSV file {file_path} is syntactically valid and compliant ({row_idx-1} rows checked).")
            return True
    except Exception as e:
        print(f"Error verifying CSV: {e}", file=sys.stderr)
        return False

def load_dotenv():
    """Lightweight, zero-dependency helper to load environment variables from .env."""
    possible_paths = [
        os.path.abspath(".env"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), ".env")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        if "=" in line:
                            k, v = line.split("=", 1)
                            v = v.strip().strip("'\"")
                            os.environ[k.strip()] = v
            break

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Multi-Modal Damage Claim Review Pipeline")
    parser.add_argument("--input", default="dataset/claims.csv", help="Path to input claims CSV")
    parser.add_argument("--output", default="output.csv", help="Path to write output predictions CSV")
    parser.add_argument("--verify", help="Only verify the specified CSV file for correctness and exit")
    parser.add_argument("--provider", help="API Provider: gemini or openai (default: auto-detected)")
    parser.add_argument("--model", help="Specific VLM model identifier")
    args = parser.parse_args()

    # 1. If only verifying a file, check and exit
    if args.verify:
        sys.exit(0 if verify_output_csv(args.verify) else 1)

    # Find repo root relative to the script location (code/main.py)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # Resolve input path (try relative first, then relative to repo_root)
    input_file_path = os.path.abspath(args.input)
    if not os.path.exists(input_file_path):
        possible_input = os.path.abspath(os.path.join(repo_root, args.input))
        if os.path.exists(possible_input):
            input_file_path = possible_input
            
    dataset_dir = os.path.dirname(input_file_path)
    
    # Locate user history and requirements
    user_history_path = os.path.join(dataset_dir, "user_history.csv")
    evidence_req_path = os.path.join(dataset_dir, "evidence_requirements.csv")
    
    if not os.path.exists(user_history_path):
        user_history_path = os.path.abspath(os.path.join(repo_root, "dataset", "user_history.csv"))
    if not os.path.exists(evidence_req_path):
        evidence_req_path = os.path.abspath(os.path.join(repo_root, "dataset", "evidence_requirements.csv"))

    print(f"Initializing loaders:")
    print(f"  Input Claims: {input_file_path}")
    print(f"  User History: {user_history_path}")
    print(f"  Requirements: {evidence_req_path}")

    # 3. Load lookup map components
    try:
        history_checker = HistoryChecker(user_history_path)
        evidence_checker = EvidenceChecker(evidence_req_path)
    except Exception as e:
        print(f"Error initializing data loaders: {e}", file=sys.stderr)
        sys.exit(1)

    # 4. Initialize VLM client
    try:
        vlm_client = VLMClient(provider=args.provider, model=args.model)
        print(f"Initialized VLM client on provider: {vlm_client.provider.upper()}, model: {vlm_client.model}")
    except Exception as e:
        print(f"Error initializing VLM client: {e}", file=sys.stderr)
        sys.exit(1)

    # 5. Load claims and process
    if not os.path.exists(input_file_path):
        print(f"Error: Input claims file not found at {input_file_path}", file=sys.stderr)
        sys.exit(1)

    output_rows = []
    with open(input_file_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        claims = list(reader)

    print(f"Loading dataset: {len(claims)} claims | History: {user_history_path} | Rules: {evidence_req_path}")
    print(f"\n[Processing Claims]")
    
    for idx, claim in enumerate(claims):
        user_id = claim.get("user_id", "").strip()
        claim_object = claim.get("claim_object", "").strip().lower()
        image_paths_str = claim.get("image_paths", "")
        raw_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
        
        start_time = time.time()
        processed = process_row(claim, history_checker, evidence_checker, vlm_client, dataset_dir)
        latency = time.time() - start_time
        
        output_rows.append(processed)
        
        # Log clean progress
        print(f"[{idx+1:2d}/{len(claims):2d}] {user_id:<8} | {claim_object:<7} | "
              f"{len(raw_paths)} img(s) -> {processed['claim_status']:<23} "
              f"({processed['issue_type']}/{processed['object_part']}) | {latency:.1f}s")

    # 6. Write output CSV
    output_cols = [
        "user_id", "image_paths", "user_claim", "claim_object", "evidence_standard_met",
        "evidence_standard_met_reason", "risk_flags", "issue_type", "object_part",
        "claim_status", "claim_status_justification", "supporting_image_ids", "valid_image", "severity"
    ]
    
    output_file_path = os.path.abspath(args.output)
    with open(output_file_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output_cols, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in output_rows:
            writer.writerow(row)

    print(f"Successfully processed all claims. Results written to: {output_file_path}")
    
    # 7. Print operational metrics
    metrics = vlm_client.get_metrics()
    print("\n===============================================")
    print("OPERATIONAL ANALYSIS")
    print("===============================================")
    print(f"Model calls:        {metrics['model_calls']}")
    print(f"Input tokens:       {metrics['input_tokens']}")
    print(f"Output tokens:      {metrics['output_tokens']}")
    print(f"Images processed:   {metrics['images_processed']}")
    print(f"Total API Cost:     ${metrics['total_cost']:.5f}")
    print(f"Total Latency:      {metrics['total_latency_seconds']:.2f}s")
    print(f"Avg Call Latency:   {metrics['total_latency_seconds']/max(1, metrics['model_calls']):.2f}s")
    print("===============================================")

    # Run automated verification of output CSV
    verify_output_csv(output_file_path)

if __name__ == "__main__":
    main()
