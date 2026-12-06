"""Export an allowlisted source-only research preview to a new directory."""

import argparse
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]
TOP = (
    ".gitignore", "LICENSE", "README.md", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md",
    "ce_config.py", "requirements.txt", "requirements-demo.txt", "requirements-hybrid.txt",
    "demo/run_demo.py", "demo/observatory.md", "demo/example.md", "docs/OFFLINE_SETUP.md",
    "docs/assets/research-preview.svg", "docs/HYBRID_CASCADE.md", "docs/EVIDENCE_PILOT.md",
    "docs/LOCAL_MODEL_EVALUATION.md",
)
RESEARCH = (
    "__init__.py", "experiment_log.py", "metrics.py", "model_eval.py", "model_eval_artifacts.json",
    "model_eval_cases.py", "model_eval_holdout.py", "model_eval_relations.py", "model_eval_report.py",
    "cascade_benchmark.py", "cascade_quality.py", "contribution_gate.py",
    "discovery_benchmark.py", "discovery_stress.py", "discovery_prose_replay.py",
    "prose_discovery_benchmark.py", "prose_discovery_stress.py", "holdout_score.py",
    "novelty_cases.py", "novelty_benchmark.py", "source_coverage_benchmark.py", "stress_audit.py", "stress_report.py",
    "science_pdf_replay.py", "science_pdf_dashboard.py", "science_pdf_dashboard.html",
    "science_pdf_questions.tsv", "stage_preview.py",
)
FIXTURES = ("coverage", "discovery", "discovery_prose", "hybrid", "prose_discovery", "prose_discovery_holdout")
FORBIDDEN = re.compile(
    r"(?i)(?:[a-z]:[\\/](?:users|coding)[\\/]|\.codex[/\\]attachments|"
    r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,})"
)


def inventory():
    paths = {ROOT / file for file in TOP}
    for folder in ("engine", "interface", "tests"):
        paths.update((ROOT / folder).glob("*.py"))
    paths.add(ROOT / "tests/fixtures/local_llm_notes.txt")
    paths.update(ROOT / "research" / file for file in RESEARCH)
    for folder in FIXTURES:
        paths.update(p for p in (ROOT / "research/fixtures" / folder).iterdir() if p.suffix in (".txt", ".md"))
    return sorted(paths)


def export(destination):
    destination = destination.resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("Stage outside the working project directory")
    files = inventory()
    for source in files:
        if not source.is_file() or source.is_symlink() or source.resolve() != source or source.stat().st_size > 512_000:
            raise ValueError(f"Unexpected release input: {source.relative_to(ROOT)}")
        # This very file defines the patterns; it has no instance of a matching value.
        if FORBIDDEN.search(source.read_text(encoding="utf-8-sig")):
            raise ValueError(f"Sensitive path or credential pattern in {source.relative_to(ROOT)}")
    destination.mkdir(parents=True, exist_ok=False)
    for source in files:
        dest = destination / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Staged {export(args.destination)} audited text files in {args.destination}")
