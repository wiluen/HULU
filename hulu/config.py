#!/usr/bin/env python3
"""Shared HULU paths and constants."""

from __future__ import annotations

from pathlib import Path

import os

from .io_utils import ARTIFACT_ROOT, normalize_fault_type

PROMPT_DIR = Path(os.environ.get("HULU_PROMPT_DIR", ARTIFACT_ROOT / "prompts"))
ATOM_PROMPT_PATH = Path(os.environ.get("HULU_ATOM_PROMPT", PROMPT_DIR / "atom_extraction.md"))
MERGE_PROMPT_PATH = Path(os.environ.get("HULU_MERGE_PROMPT", PROMPT_DIR / "atom_merge.md"))
OUTPUT_ROOT = Path(os.environ.get("HULU_OUTPUT_ROOT", ARTIFACT_ROOT / "outputs"))

def output_root(system: str = "boutique", fault_type: str = "service") -> Path:
    fault_type = normalize_fault_type(fault_type)
    return OUTPUT_ROOT / system / fault_type

MIN_BUCKET_ATOMS = 3
DEFAULT_MERGE_CHUNK_SIZE = 20
DEFAULT_CANDIDATE_FILE = "candidate_atoms_v3.yaml"
REFINED_CANDIDATE_FILE = "candidate_atoms_v3_refined.yaml"
DEFAULT_ALL_ATOMS_FILE = "all_atoms.yaml"
REFINED_ALL_ATOMS_FILE = "all_atoms_refined.yaml"
