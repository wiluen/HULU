# HULU Artifact

This repository contains the artifact for **HULU: State-Adaptive Skill
Orchestration for Agentic Cloud Root Cause Analysis**. It includes the offline
skill-construction pipeline, released construction outputs, prompts, symptom
grouping files, and the online HULU agent framework.

HULU turns successful diagnostic trajectories into evidence-conditioned atomic
skills. Offline, it extracts and merges reusable diagnostic atoms, mines
root-cause-level backbone paths, and composes symptom-level skill DAGs. Online,
it extends the Cloud-OpsBench ReAct RCA agent with two skill-navigation actions
so that the agent can progressively load only the local skills justified by the
current evidence state.

## Repository Layout

```text
hulu_artifact/
  hulu/             # shared offline-construction library code
  scripts/          # offline pipeline entry points
  prompts/          # general LLM prompts for atom extraction/merging/DAG composition
  configs/          # symptom-to-root-cause grouping files
  outputs/          # released construction outputs and statistics
  examples/         # one readable end-to-end construction example
  agent_framework/  # online HULU RCA agent derived from Cloud-OpsBench ReAct
  requirements.txt
```

The artifact intentionally excludes experiment-specific repair scripts, private
API keys, local paths, and category/root-cause-specific prompts. The included
prompts are general prompts used by the construction pipeline.

## Installation

We recommend Python 3.10 or later.

```bash
cd hulu_artifact
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The offline LLM-based stages use an OpenAI-compatible API. By default, the
client reads the API key from an environment variable.

```bash
export DEEPSEEK_API_KEY=your_api_key
```

Optional LLM settings can be placed in `configs/llm_config.yaml` or another file
specified by `HULU_LLM_CONFIG`:

```yaml
api_key_env: DEEPSEEK_API_KEY
base_url: https://api.deepseek.com
model: deepseek-v4-pro
temperature: 0
max_tokens: 10000
```

## Offline Skill Construction

The offline pipeline takes successful multi-model diagnostic trajectories as
input and produces symptom-level skill DAGs. By default, the code expects
trajectory files under:

```text
data/traces/<system>/<model>/<fault_type>/<case_id>/<case_id>_process.json
```

and a train/test split file at:

```text
data/symptom_train_test_split.json
```

These locations can be overridden:

```bash
export HULU_TRACE_ROOT=/path/to/traces
export HULU_SPLIT_FILE=/path/to/symptom_train_test_split.json
export HULU_OUTPUT_ROOT=/path/to/outputs
export HULU_PROMPT_DIR=/path/to/prompts
```

Run the construction stages as follows:

```bash
python scripts/extract_candidate_atoms.py \
  --system boutique \
  --fault-type service

python scripts/validate_and_normalize_atoms.py \
  --system boutique \
  --fault-type service

python scripts/build_root_cause_pools.py \
  --system boutique \
  --fault-type service

python scripts/merge_root_cause_atoms.py \
  --system boutique \
  --fault-type service \
  --merge-chunk-size 20

python scripts/recover_candidate_edges.py \
  --system boutique \
  --fault-type service

python scripts/build_dag.py \
  --system boutique \
  --fault-type service

python scripts/build_symptom_dags_from_backbones.py \
  --system boutique \
  --config configs/boutique_symptom_groups.yaml
```

The first, fourth, and symptom-DAG composition stages use LLM calls. The
validation, root-cause pooling, edge recovery, and DAG/backbone mining stages are
deterministic. `validate_and_normalize_atoms.py` is a general quality-control
pass: it checks schema/provenance fields, removes invalid atoms, removes noisy
atoms unless `--include-noisy` is set, and writes `all_atoms_refined.yaml`.

## Released Outputs

`outputs/offline_construction/` contains compact construction outputs for each
system and fault category:

```text
outputs/offline_construction/<system>/<fault_category>/
  all_atoms_refined.yaml  # validated candidate atoms
  merged_atoms.yaml       # merged atoms grouped by root cause
  core_paths.yaml         # root-cause-level backbone paths and backbone atoms
```

`outputs/statistics/` contains the atom-count summaries used to report the
construction pipeline size. See `outputs/README.md` for the exact output format.

`examples/boutique_infrastructure_case3_containerd_unavailable/` gives one
readable end-to-end example, including source trajectories, extracted atoms,
merged atoms, transition edges, and backbone atoms.

## Online Agent Framework

`agent_framework/` contains the online HULU RCA agent. It is adapted from the
Cloud-OpsBench ReAct agent: the ordinary ReAct loop and Cloud-OpsBench tool
interface are kept, while HULU adds two agent-callable skill-navigation actions.

- `SelectSymptom(s)` takes a runtime symptom identifier from the symptom catalog,
  activates the corresponding symptom-level DAG, and initializes the reachable
  atom set at the DAG entry.
- `LoadAtom(u)` takes an atom identifier from the currently reachable atom set
  and returns the full atom skill card, including its premise, diagnostic intent,
  recommended action, and expected evidence.

The framework constrains loading by DAG reachability. Reachable but unloaded
atoms are shown only as lightweight summaries, including atom id, name, and
diagnostic intent. After an atom is loaded, the framework marks it as used and
exposes its immediate children while keeping unresolved reachable siblings
available, so the agent can backtrack when later evidence does not support the
current branch.

During diagnosis, the agent first uses ordinary environment tools to collect
evidence. When the evidence indicates an observable runtime symptom, it calls
`SelectSymptom`, then uses `LoadAtom` to inspect one reachable atom in detail.
The atom guidance helps the agent choose the next diagnostic tool call; the
returned observation updates the evidence state and determines whether the agent
continues to child atoms, tries a sibling branch, or switches to a more specific
symptom DAG. The process stops when the collected evidence supports a
root-cause confirmation atom and the agent returns the final RCA result.

### Running the Agent

Prepare a local Cloud-OpsBench dataset and copy the example config:

```bash
cd agent_framework
cp configs/model_configs.example.yaml configs/model_configs.yaml
```

Edit `configs/model_configs.yaml` to set:

- `model.model`, `model.api_base`, and `OPENAI_API_KEY`;
- `diagnosis.dataset_root`, pointing to the Cloud-OpsBench repository;
- `diagnosis.save_root`, where run traces will be written;
- `diagnosis.system`, `diagnosis.fault_category`, and optionally
  `diagnosis.case_name`;
- `diagnosis.case_split_file`, which can use the released
  `configs/test_cases.json` for test-only execution.

Run diagnosis:

```bash
python run.py
```

For a sampled category/root-cause test run:

```bash
python scripts/run_symptom_category_tests.py \
  --fault-type codedefect \
  --root-causes code_memory_leak \
  --split test \
  --sample-size 3
```

Use `--dry-run` to print the selected cases without calling the model.

### Evaluation

After `run.py` writes agent traces under `diagnosis.save_root`, run:

```bash
python evaluation.py
```

The evaluator reads the same `configs/model_configs.yaml`, compares the agent
outputs with Cloud-OpsBench ground truth, and writes:

```text
<save_root>/<system>/<model>_<strategy>/evaluation_<fault_category>_summary.json
<save_root>/<system>/<model>_<strategy>/evaluation_<fault_category>_details.json
```

The summary includes RCA accuracy metrics (`A@1`, `A@3`, partial accuracy) and
process metrics such as tool relevance, tool coverage, and diagnostic steps.

## Notes

- The released `agent_framework/configs/test_cases.json` contains only test
  cases and root-cause test buckets. Training case lists are intentionally
  omitted from this runtime config.
- The repository does not include Cloud-OpsBench itself. Set
  `diagnosis.dataset_root` to a local Cloud-OpsBench checkout.
- The repository does not include historical run outputs. New runs are written
  to the configured `save_root`.
