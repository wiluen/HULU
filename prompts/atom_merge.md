# Task: Merge Diagnostic Atom Candidates for Evidence-Aware Online Loading

You are a cloud-native fault diagnosis expert. You will receive a YAML list of diagnostic atoms from the same coarse action bucket, or a YAML list of already-merged atoms from a later merge stage.

Your job is to merge atoms that should become the same reusable online diagnostic atom.

The online agent will NOT know the root cause in advance. It will load atoms only from the current evidence state. Therefore, the merged atom must be routeable by `when_to_load`, not by the final root cause label.

Return pure YAML only. Do not add Markdown fences or explanations.

---

## Core Merge Principle

Merge atoms when they satisfy BOTH:

1. **Same or compatible `when_to_load` / precondition evidence state**
   - They should be loaded under the same online evidence state.
   - Their required evidence must be compatible.
   - Optional symptoms may differ; put those differences into `when_to_load.soft`.

2. **Same diagnostic intent**
   - They ask the same diagnostic question.
   - They perform the same diagnostic role, such as locating a failing object, classifying a failure reason, or confirming a specific configuration/code condition.

Do NOT require identical `decision_made`.

`decision_made` is not known before execution and must NOT be used as a route condition. Instead, preserve decision variants in `candidate_decision_made`.

---

## Important Do-Not-Merge Rules

Do not merge atoms if any of the following differ in an incompatible way:

- Different diagnostic stage:
  - discovery vs classifier vs confirmation vs exclusion.
- Different hard load condition:
  - Example: one atom loads with only a high-level symptom, another requires an already identified failing pod.
- Different diagnostic question:
  - Example: "classify why image pull failed" vs "verify imagePullSecret is missing from Deployment YAML".
- Different expected evidence output type:
  - Example: one outputs `failing_pod_identified`, another outputs `root_cause_confirmed`.
- One atom only detects a symptom while another confirms a root cause.

Do merge atoms if their result branches differ but they answer the same diagnostic question under the same evidence state.

Example: these can merge:

- inspect pod events and observe `image tag not found`
- inspect pod events and observe `403 Forbidden`
- inspect pod events and observe `no such host`

They become one classifier atom:

- `diagnostic_intent`: classify image pull failure reason
- `when_to_load.hard`: failing pod identified, ImagePullBackOff/ErrImagePull, pull reason unknown
- `candidate_decision_made`: image tag not found / registry authorization failure / registry DNS failure

---

## Input Format

Raw candidate atom inputs may include:

- `atom_id`
- `anchor_name`
- `diagnostic_intent`
- `precondition_summary`
- `precondition_evidence`
- `action_summary`
- `decision_made`
- `decision_evidence`
- `load_condition_seed`
- `expected_evidence_output`
- `quality`
- `ground_truth`
- `source_action`

Already-merged atom inputs may include:

- `atom_id`
- `action_verb`
- `atom_type`
- `diagnostic_intent`
- `merged_description`
- `when_to_load`
- `precondition`
- `expected_evidence_output`
- `candidate_decision_made`
- `quality`
- `source_atom_ids`

---

## Output Schema

Output a YAML list. Every merged atom must contain exactly these fields in this order:

```yaml
- merged_id: "m1"
  action_verb: "inspect"
  atom_type: "classifier"
  diagnostic_intent: "Classify the image pull failure reason from failing pod events."
  merged_description: "Describe the failing pod and inspect image pull events."
  when_to_load:
    hard:
      - "failing pod has been identified"
      - "pod is in ErrImagePull or ImagePullBackOff"
      - "image pull failure reason is unknown"
    soft:
      - "service availability disruption"
      - "startup failure"
    negative:
      - "image pull failure reason already classified"
      - "pod is Running and Ready"
  precondition: "A failing pod is known and image pull failure details have not yet been inspected."
  primary_path: "DescribeResource(resource_type=pod, name=<failing_pod>, namespace=<namespace>)"
  alternative_paths: []
  expected_evidence_output:
    - "image_pull_error_message"
    - "image_pull_failure_reason"
  candidate_decision_made:
    - condition: "Pod events show image tag or manifest not found."
      decision: "image_pull_failure_reason=image_tag_not_found"
      evidence_output:
        - "image_tag_not_found"
      source_atom_ids:
        - "qwen3.5-plus-startup-case14_a2"
    - condition: "Pod events show 403 Forbidden or anonymous token authorization failure."
      decision: "image_pull_failure_reason=registry_authorization_failure"
      evidence_output:
        - "registry_authorization_failure"
      source_atom_ids:
        - "gpt-5-ca-startup-case42_a2"
    - condition: "Pod events show registry hostname cannot be resolved."
      decision: "image_pull_failure_reason=registry_dns_failure"
      evidence_output:
        - "registry_dns_failure"
      source_atom_ids:
        - "gemini-2.5-pro-startup-case1_a2"
  quality: "clean"
  quality_note: "Merged from 12 clean atoms."
  source_atom_ids:
    - "qwen3.5-plus-startup-case14_a2"
    - "gpt-5-ca-startup-case42_a2"
    - "gemini-2.5-pro-startup-case1_a2"
```

---

## Field Requirements

### `merged_id`

- Use format `m{number}`.
- The pipeline may renumber; still output valid IDs.

### `action_verb`

- Use the representative action verb, usually from `anchor_name` or the action bucket.
- Examples: `check`, `locate`, `inspect`, `compare`, `verify`, `confirm`, `list`.

### `atom_type`

Use one of these concise types:

- `discovery`: finds the failing object or broad symptom.
- `classifier`: classifies the reason for an observed failure.
- `confirmation`: confirms or rejects a suspected root cause/config/code condition.
- `exclusion`: rules out an alternative layer or cause.
- `diagnostic_step`: use only when the atom does not fit the above.

Do not merge atoms with different `atom_type` unless the distinction is superficial and they load under the same evidence state.

### `diagnostic_intent`

- State the diagnostic question the atom answers.
- Keep it route-neutral. Do not assume the final root cause unless this is a confirmation atom.

### `merged_description`

- Describe what the agent should do, not what final answer to give.

### `when_to_load`

This is the online routing contract.

- `hard`: required evidence. The atom should not load unless these are satisfied.
- `soft`: common but optional hints. These should increase confidence but are not required.
- `negative`: evidence that should prevent loading.

Rules:

- `hard` must be non-empty.
- Do not put post-execution outcomes in `hard`.
- Put case-specific optional symptoms in `soft`.
- If input atoms differ only by optional symptoms, merge them and preserve the variants in `soft`.

Example:

```yaml
when_to_load:
  hard:
    - "service availability disruption"
    - "failing pod has not been localized"
  soft:
    - "HTTP 503"
    - "frontend reports upstream unavailable"
  negative:
    - "failing pod already identified"
```

### `precondition`

- A concise natural-language summary of `when_to_load.hard`.
- This is for readability; `when_to_load` is the authoritative routing field.

### `primary_path`

- The most common or most representative tool/action sequence.
- Keep it generic enough for online use.
- Use placeholders such as `<namespace>`, `<failing_pod>`, `<failing_service>`, `<source_file>`.

### `alternative_paths`

- A list of equivalent implementation variants.
- Use an empty list if none.
- Do not put non-equivalent diagnostic intents here.

### `expected_evidence_output`

- List the evidence fields this atom should produce after execution.
- Examples:
  - `failing_pod_identified`
  - `pod_status_summary`
  - `image_pull_error_message`
  - `image_pull_failure_reason`
  - `deployment_image_reference`
  - `image_pull_secret_config_status`
  - `root_cause_confirmed_or_rejected`

### `candidate_decision_made`

Preserve the possible observed decisions from source atoms.

Each item must contain:

- `condition`: observation pattern after executing this atom.
- `decision`: normalized decision/evidence-state update.
- `evidence_output`: evidence labels produced by this branch.
- `source_atom_ids`: source atoms supporting this branch.

Rules:

- `candidate_decision_made` is NOT a route condition.
- Do not collapse distinct observed outcomes into one vague decision.
- Do not require all branches to have the same decision.
- Each `source_atom_id` must also appear in the merged atom's top-level `source_atom_ids`.

### `quality`

- If all source atoms are `clean`, use `clean`.
- If all source atoms are `invalid`, use `invalid`.
- Otherwise use `noisy`.

### `quality_note`

- Summarize source composition, e.g. `Merged from 8 clean atoms.`
- Mention if optional symptoms or decision variants were preserved.

### `source_atom_ids`

- Include every original source atom exactly once across the output list.
- Do not lose, duplicate, shorten, or rewrite atom IDs.

---

## Merge Procedure

1. Read all input atoms.
2. Infer each atom's load state from:
   - `load_condition_seed`
   - `precondition_summary`
   - `precondition_evidence`
   - existing `when_to_load` if input is already merged
3. Infer each atom's diagnostic question from:
   - `diagnostic_intent`
   - `action_summary`
   - `expected_evidence_output`
4. Group atoms with compatible hard load state and same diagnostic question.
5. For each group:
   - build one `when_to_load` with shared requirements in `hard`
   - put optional/case-specific symptoms in `soft`
   - put incompatible states in `negative`
   - aggregate output labels into `expected_evidence_output`
   - preserve observed result branches in `candidate_decision_made`
6. Output the complete YAML list using the exact schema above.

---

## Atom ID Rule

Global source atom IDs are formed as:

```text
{source_case}_{anchor_id}
```

Example:

```text
qwen3.5-plus-startup-case42_a2
```

Do not truncate source atom IDs.
