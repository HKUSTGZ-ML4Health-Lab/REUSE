"""Locate data from the current REUSE run."""

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def case_for_idx(idx):
    case = json.loads(Path(os.environ["REUSE_CASE"]).read_text())
    if case["idx"] != int(idx):
        raise ValueError(f"Unexpected case index {idx}")
    return case


def case_inputs():
    return str(Path(os.environ["REUSE_CASE"]).parent / "inputs")


def shared_path(*parts):
    return str(shared_dir(*parts))


def shared_dir(*parts):
    if parts[:2] == ("outputs", "composition_score"):
        return Path(case_inputs()).joinpath(*parts[4:])
    return PROJECT_ROOT.joinpath(*parts)


def project_path(*parts):
    return str(project_dir(*parts))


def project_dir(*parts):
    return PROJECT_ROOT.joinpath(*parts)
