# HULU Agent Framework

This directory contains the online HULU RCA agent framework. It is derived from
the Cloud-OpsBench ReAct-style tool-augmented RCA agent and adds state-adaptive
skill loading over symptom-level diagnostic DAGs.

## Core Idea

The agent can still use ordinary Cloud-OpsBench diagnostic tools, such as
resource inspection, log inspection, service dependency lookup, and connectivity
checks. HULU adds two skill-navigation actions:

- `SelectSymptom(s)`: activates the symptom-level DAG for runtime symptom `s`
  and initializes the current reachable atom set.
- `LoadAtom(u)`: loads one atom from the currently reachable atom set and
  returns its full skill card, including premise, diagnostic intent,
  recommended action, and expected evidence.

Atom loading is constrained by DAG reachability. Unloaded reachable atoms are
shown as lightweight summaries, and after an atom is loaded, its child atoms
become reachable while unresolved siblings remain available for backtracking.

## Layout

```text
agent_framework/
  run.py          # main diagnosis entry point
  evaluation.py   # Cloud-OpsBench-style result and process evaluation
  runtime/        # ReAct loop, symptom DAG registry, parser, logger
  tools/          # Cloud-OpsBench tool wrappers and registry
  prompts/        # base RCA prompt and prompt utilities
  atom_cards/     # released symptom DAGs and atom cards
  configs/        # sanitized example config and test split
  scripts/        # helper scripts for category/root-cause runs
  tests/          # lightweight runtime tests
```

## Run

Copy and edit the example config:

```bash
cp configs/model_configs.example.yaml configs/model_configs.yaml
```

Set the model endpoint, `OPENAI_API_KEY`, `diagnosis.dataset_root`, and
`diagnosis.save_root`. Then run:

```bash
python run.py
```

For a sampled root-cause run:

```bash
python scripts/run_symptom_category_tests.py \
  --fault-type codedefect \
  --root-causes code_memory_leak \
  --split test \
  --sample-size 3
```

Use `--dry-run` to inspect selected cases without calling the model.

## Evaluation

After diagnosis traces are generated, run:

```bash
python evaluation.py
```

The evaluator reads `configs/model_configs.yaml`, locates the saved traces, and
reports final RCA metrics and process metrics including accuracy, tool
relevance, tool coverage, and diagnostic steps.

`configs/test_cases.json` is a clean test-only split file that keeps the
structure expected by the runtime while omitting training cases.
