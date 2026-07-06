import os
import sys
import subprocess

def main():
    # Find code/evaluation/main.py path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target_script = os.path.join(script_dir, "evaluation", "main.py")
    
    if not os.path.exists(target_script):
        print(f"Error: Evaluation script not found at {target_script}", file=sys.stderr)
        sys.exit(1)
        
    # Execute the evaluation script with the same python interpreter and arguments
    result = subprocess.run([sys.executable, target_script] + sys.argv[1:])
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
