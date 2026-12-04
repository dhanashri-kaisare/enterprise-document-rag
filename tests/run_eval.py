import json
import re
import subprocess
import sys
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    total_cases = len(json.load(f))

res = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/test_rag_eval.py", "-v", "--tb=short"],
    capture_output=True,
    text=True,
)
print(res.stdout)
print(res.stderr)

match = re.search(r"(\d+) passed", res.stdout)
passed = int(match.group(1)) if match else 0
pass_rate = (passed / total_cases) * 100 if total_cases else 0.0
print(f"Evaluation Pass Rate: {passed}/{total_cases} ({pass_rate:.1f}%)")

sys.exit(0 if pass_rate >= 85.0 else 1)