# Example: Boutique Infrastructure Case 3

This directory contains one end-to-end example of the offline HULU construction pipeline.
The case is from the training split:

- System: Online Boutique
- Category: infrastructure
- Case id: 3
- Root cause: `containerd_unavailable`
- Fault object: `node/worker-01`

## Files

- `metadata.json`: Cloud-OpsBench case metadata and ground truth.
- `input_trajectories/`: successful ReAct diagnostic trajectories from the four source models used for construction.
- `atom_outputs/candidate_atoms_case3.yaml`: diagnostic atoms extracted from the four trajectories of this case.
- `atom_outputs/root_cause_atoms.yaml`: all candidate atoms collected for the same root cause across training cases.
- `atom_outputs/merged_atoms_all_verbs.yaml`: merged root-cause-level atoms after deduplication.
- `atom_outputs/atom_to_merge_id.yaml`: mapping from extracted source atoms to merged atom ids.
- `atom_outputs/candidate_edges.yaml`: recovered adjacent atom transitions and frequencies.
- `atom_outputs/backbone_path.yaml`: mined root-cause-level backbone path.
- `atom_outputs/backbone_atoms.yaml`: merged atom cards used by the backbone path.
- `atom_outputs/dag_stats.yaml`: summary statistics for transition recovery and backbone mining.
