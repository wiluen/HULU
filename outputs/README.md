# Released Outputs

This directory contains the compact offline construction outputs used by the
HULU artifact.

```text
offline_construction/<system>/<fault_category>/
  all_atoms_refined.yaml  # validated candidate atoms extracted from trajectories
  merged_atoms.yaml       # merged atomic skills grouped by root cause
  core_paths.yaml         # root-cause-level backbone path, edges, and atoms

statistics/
  boutique_atom_pipeline_counts.csv
  trainticket_atom_pipeline_counts.csv
```

Intermediate construction files, such as verb-level merge batches, source atom
to merged atom maps, and detailed reports, are intentionally omitted from this
released output directory to keep the artifact readable. They can be regenerated
by running the scripts in `scripts/`.
