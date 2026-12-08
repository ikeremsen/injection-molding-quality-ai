"""Quick look without the datasets: rebuild the report figures from the CSVs in results/tables.

Run from the repository root (after `pip install -e .`):
    python scripts/make_figures_from_tables.py            # writes to preview/
    python scripts/make_figures_from_tables.py some/dir   # or to another folder

It reruns the plotting parts of phase2_report.py, phase3_report.py and
phase4_report.py (no model fitting), but writes the figures and markdown
summaries to a separate folder, so results/ is never overwritten. The output
should match results/figures/ (it does on the machine the results were made on).
Takes well under a minute.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORTS = ["phase2_report.py", "phase3_report.py", "phase4_report.py"]


def main(out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "IMQAI_REPORT_DIR": str(out_dir)}
    t0 = time.time()
    for script in REPORTS:
        # A fresh interpreter per report, so plot styles of one report cannot leak into the next.
        subprocess.run([sys.executable, str(REPO / "scripts" / script)], env=env, check=True)
    pngs = sorted(p.name for p in out_dir.glob("*.png"))
    print(f"\n{len(pngs)} figures in {out_dir} ({time.time() - t0:.0f} s):")
    for name in pngs:
        print("  ", name)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "preview")
