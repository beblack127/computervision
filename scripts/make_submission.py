"""Build the Final submission zip: code + small result files + the report (one zip, as the LMS asks).

    python scripts/make_submission.py --report path/to/Final_Report.pdf [--out JaehyunKim_Assignment2_Final.zip]

What goes in (only files tracked by git, so caches/checkpoints/data can never slip in):
  report/<report file>                       the report you pass with --report (pdf or docx)
  code/README.md                             = docs/SUBMISSION_README.md (code map, report -> script -> result)
  code/{src,analysis,proxy,scripts,notebooks,tests}/, code/requirements-colab.txt
  code/experiments/results/**                small JSON/MD evidence for every number in the report
  code/experiments/LOG.md
  code/docs/{BASELINE_XPOOL,DATASET_FACTSHEET,DATASET_FACTSHEET_TABLES}.md   reproduction notes
What stays out:
  third_party/xpool  official code; scripts/setup_xpool.sh clones it at the pinned commit (not ours to ship)
  internal planning / collaboration notes (docs/HANDOFF, COLLAB, ROADMAP, IDEAS, *_OUTLINE, OVERNIGHT_REPORT,
  RELATED_WORK, CLAUDE.md, AGENTS.md), checkpoints, videos, frame caches, Drive-only dumps.
"""
import argparse, os, subprocess, sys, zipfile

INCLUDE_DIRS = ["src", "analysis", "proxy", "scripts", "notebooks", "tests", "experiments/results"]
INCLUDE_FILES = ["requirements-colab.txt", "experiments/LOG.md", "docs/BASELINE_XPOOL.md",
                 "docs/DATASET_FACTSHEET.md", "docs/DATASET_FACTSHEET_TABLES.md"]
README_SRC = "docs/SUBMISSION_README.md"
MAX_MB = 50


def tracked(root):
    out = subprocess.run(["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True).stdout
    return [p for p in out.splitlines() if p]


def select(files):
    keep = [f for f in files if f in INCLUDE_FILES or any(f.startswith(d + "/") for d in INCLUDE_DIRS)]
    return sorted(f for f in keep if "__pycache__" not in f and not f.endswith((".pth", ".pt", ".npy")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", help="final report (.pdf or .docx); omit only for a dry run")
    ap.add_argument("--out", default="JaehyunKim_Assignment2_Final.zip")
    ap.add_argument("--dry_run", action="store_true", help="list what would be zipped, write nothing")
    a = ap.parse_args()
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True).stdout.strip()
    files = select(tracked(root))
    missing = [f for f in INCLUDE_FILES + [README_SRC] if not os.path.exists(os.path.join(root, f))]
    if missing:
        sys.exit(f"missing files: {missing}")
    if not a.dry_run:
        if not a.report or not a.report.lower().endswith((".pdf", ".docx")) or not os.path.exists(a.report):
            sys.exit("--report must point to an existing .pdf or .docx")
    size = sum(os.path.getsize(os.path.join(root, f)) for f in files)
    print(f"{len(files)} code/result files, {size / 1e6:.1f} MB before compression")
    for top in sorted({f.split('/')[0] if not f.startswith('experiments/') else 'experiments' for f in files}):
        print(f"  code/{top}/: {sum(1 for f in files if f.startswith(top))} files")
    if a.dry_run:
        return
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(a.report, f"report/{os.path.basename(a.report)}")
        z.write(os.path.join(root, README_SRC), "code/README.md")
        for f in files:
            z.write(os.path.join(root, f), f"code/{f}")
    mb = os.path.getsize(a.out) / 1e6
    print(f"wrote {a.out} ({mb:.1f} MB)" + ("  WARNING: larger than expected" if mb > MAX_MB else ""))
    with zipfile.ZipFile(a.out) as z:
        bad = z.testzip()
        print("zip check:", "OK" if bad is None else f"corrupt member {bad}")


if __name__ == "__main__":
    main()
