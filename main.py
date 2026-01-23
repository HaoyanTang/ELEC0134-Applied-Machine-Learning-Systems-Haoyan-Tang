import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_script(script_path: Path):
    cmd = [sys.executable, str(script_path)]
    print(f"\n[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

def main():
    parser = argparse.ArgumentParser(description="AMLS 25/26 Final Test")
    parser.add_argument(
        "--model",
        choices=["svm", "cnn", "all"],
        default="all",
        help="Which model to test",
    )
    args = parser.parse_args()

    if args.model in ("svm", "all"):
        print("\n=== Model A: SVM ===")
        run_script(ROOT / "Model_A" / "test.py")

    if args.model in ("cnn", "all"):
        print("\n=== Model B: CNN ===")
        run_script(ROOT / "Model_B" / "test.py")

if __name__ == "__main__":
    main()