"""Run the five steps in order and keep complete terminal output."""
import subprocess
import sys
import platform
from common import ROOT, RESULTS, save_json

STEPS = ("01_explore_data.py", "02_visualize.py", "03_check_images.py",
         "04_make_splits.py", "05_check_duplicates.py")


def main():
    import torch
    environment = {"python": sys.version, "platform": platform.platform(),
                   "machine": platform.machine(), "torch": torch.__version__,
                   "mps_built": torch.backends.mps.is_built(),
                   "mps_available": torch.backends.mps.is_available()}
    print(environment, flush=True)
    save_json(RESULTS / "environment.json", environment)
    logs = RESULTS / "logs"
    logs.mkdir(exist_ok=True)
    for step in STEPS:
        print(f"\nRunning {step}", flush=True)
        with (logs / step.replace(".py", ".log")).open("w") as log:
            process = subprocess.Popen([sys.executable, "-u", str(ROOT / "src" / step)],
                                       cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = process.wait()
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
