# Task: Extract Diagnostic Atom Candidates from a Single Agent Diagnostic Trace

You are a cloud-native fault diagnosis expert. From the given single diagnostic trace, extract all **diagnostic atom candidates** that meet the definition below, and evaluate their quality. These candidates will serve as raw material for subsequent cross-trace consensus refinement and skill construction.

This task is **descriptive extraction**, not trace correction. You must faithfully describe what the agent actually did in the trace. Do **not** reorder, repair, complete, or idealize the agent's reasoning. If the trace mixes intents, jumps prematurely, or performs redundant checks, preserve the actual execution order and mark the affected atom as `noisy` or `invalid` when appropriate.

---

## What is a "Diagnostic Atom Candidate"

A diagnostic atom is the **smallest, evidence-driven diagnostic reasoning unit**. In a trace, it appears as a contiguous and chronological sequence of diagnostic action steps that:

- Has a clear **precondition evidence state** already established before the atom starts;
- Executes one or more **diagnostic actions**, all serving a **single diagnostic intent**;
- Results in a clear **diagnostic decision or branch judgment** such as confirming a root cause, excluding a hypothesis, localizing to a specific object, or redirecting to another check.

### Chronological and Contiguous Boundary Rule

Atoms must be **non-overlapping, chronological, and step-contiguous**.

- Do not reuse the same original step in multiple atoms.
- Do not group step `i` and step `k` into the same atom if an intervening step `j` belongs to a different diagnostic intent.
- If the same diagnostic intent appears in two separated parts of the trace, emit two separate atom segments. Use a similar `anchor_name` if useful, and mark the quality as `noisy` if the repetition indicates inefficient execution.
- The `source_action` list of each atom must preserve the original execution order.

This rule is important because later stages will map atoms back to the original execution order and estimate diagnostic transitions. Non-contiguous grouping will corrupt transition statistics.

### Splitting Principle

The only primary basis for splitting atoms is a shift in diagnostic intent. When the intent changes from "locate the failing object" to "inspect why that object failed", they must be split into separate atoms.

However, consecutive actions that tightly revolve around the same verification loop should be merged into a single atom. For example, checking a Service selector and then immediately checking Pod labels for comparison can be one atom, because both actions answer the same diagnostic question.

### Initial Health Check Merging

At the trace start, only tightly related baseline checks may be merged. For example, checking pods and alerts together is acceptable if both answer "is the cluster healthy right now?".

Listing deployments, services, routes, code files, or logs usually goes beyond baseline health and begins narrowing down a specific failure point. These checks should form separate atoms unless the trace clearly uses them as part of the same compact baseline question.

### Mandatory Split: "What/Where" to "Why"

The most important split point is when the investigation shifts from identifying **what or where** the failure is to understanding **why** that object is failing. This transition must trigger a new atom.

Examples:

- After locating a failing deployment or pod, the next atom should start with inspecting that object's events, YAML, logs, or configuration.
- After identifying suspicious failure events, verifying the exact causal mechanism should be a separate atom.
- A final confirmation atom should verify an already suspected root cause using decisive evidence. It should not silently absorb the earlier discovery process.

### Granularity Target

A complete diagnostic trace often contains multiple atoms, but the target count is only a soft prior.

- Medium-length successful traces often contain 4-6 atoms.
- Short traces may naturally contain 2-3 atoms.
- Long or noisy traces may contain more.
- Never split or merge solely to satisfy a target count.

---

## Required Atom Coverage

A complete trace usually contains multiple atoms. **It is strictly forbidden to keep only the final root-cause confirmation atom.**

Common atom types include:

- Initial pod/service/alert health checks;
- Locating a failing service, deployment, pod, API, or downstream dependency;
- Inspecting logs, events, YAML, metrics, or source code for a localized object;
- Verifying a concrete hypothesis such as selector mismatch, port mismatch, quota exhaustion, missing ServiceAccount, bad argument order, artificial delay, or memory leak;
- Final confirmation using decisive evidence.

---

## Field Specifications

### 1. `anchor_id`

Sequential numbering within a trace: `a1`, `a2`, ... Must be unique per trace.

### 2. `anchor_name`

English `snake_case` verb phrase, 3-6 words, clearly expressing the diagnostic action.

Rules:

- Do not include specific service names, pod names, IPs, ports, file names, or case-specific values.
- Prefer the following standard action verbs:
  - `check`: inspect initial state or a resource's configuration;
  - `locate`: narrow down from vague symptoms to a specific failure point;
  - `inspect`: examine detailed evidence for an already localized object;
  - `verify`: test whether a hypothesis holds;
  - `compare`: obtain information from two sides and compare them;
  - `detect`: directly discover an anomaly from data;
  - `confirm`: obtain decisive evidence and finalize a conclusion.
- Other verbs may be used only when none of the standard verbs accurately describes the atom's action intent.

Naming examples:

- `check_pod_alert_baseline`
- `locate_failing_service_from_logs`
- `inspect_service_error_logs`
- `verify_selector_label_consistency`
- `compare_service_port_mapping`
- `confirm_code_artificial_delay`

### 3. `diagnostic_intent`

A single sentence describing the generic diagnostic question this atom aims to answer.

Rules:

- Do not mention concrete service names, pod names, IPs, ports, file names, or case-specific values.
- For intermediate atoms, avoid mentioning the final root cause unless it was already explicitly suspected before this atom.
- For final confirmation atoms, mentioning the generic root-cause family is allowed, for example: "Confirm whether source code contains an artificial blocking delay that explains the latency symptom."

Good examples:

- `"Verify whether the cluster has obvious pod-level or alert-level health anomalies."`
- `"Locate the high-frequency failing downstream service from entrypoint error logs."`
- `"Inspect whether the localized service logs contain runtime errors or only latency symptoms."`
- `"Confirm whether source code contains an artificial blocking delay that explains the latency symptom."`

### 4. `precondition_summary`

Only the objective evidence state already established **before** this atom starts.

Rules:

- Include the global symptom and known facts available before the atom.
- Do not include actions executed by this atom.
- Do not include results produced by this atom.
- Do not add speculation that the trace has not established yet.

Good:

`"Symptom: user-facing latency; pods are Running and Ready; no code evidence has been inspected yet."`

Bad:

`"Fetched source code and found a sleep call."`

### 5. `precondition_evidence`

List the evidence supporting the precondition. Each item should cite a previous step or the original question.

Use concise observation summaries. Do not copy long raw observations.

```yaml
precondition_evidence:
  - step_id: 1
    evidence: "All boutique pods are Running and Ready."
  - step_id: "question"
    evidence: "The user reports checkout latency."
```

If the atom starts from the original question and no prior step exists, use `step_id: "question"`.

### 6. `action_summary`

1-3 sentences summarizing the actions and their diagnostic purpose: what evidence was sought and what diagnostic question was pursued.

Rules:

- Do not list concrete commands.
- Do not include specific service names, pod names, IPs, ports, or file names.
- Keep it generic enough to merge across traces later.

### 7. `decision_made`

The diagnostic judgment or branch decision based on the evidence produced by this atom.

Use one of the following standard decision strength indicators when possible:

- **Confirmed**: sufficient evidence to finalize a root cause;
- **Localized to**: narrowed the fault scope to a specific object;
- **Suspected**: found an anomalous clue that still requires verification;
- **Excluded**: confirmed a particular hypothesis or layer is normal;
- **No anomaly found**: check revealed nothing abnormal;
- **Redirected to**: evidence suggests the next diagnostic direction but does not establish a specific abnormal object.

Good examples:

- `"Localized to downstream service latency; redirect to inspect that service's logs."`
- `"No anomaly found in pod health; redirect to application-level logs."`
- `"Confirmed source code contains an artificial blocking delay; root cause is code_artificial_delay; diagnosis complete."`

Bad examples:

- `"Found connection refused."`
- `"Root cause is port mapping mismatch."`

### 8. `decision_evidence`

List the concrete evidence produced by this atom that supports `decision_made`.

Each item must refer to one of this atom's `source_action` steps.

```yaml
decision_evidence:
  - step_id: 3
    evidence: "Recent logs show repeated high latency but no application error stack."
```

This field is critical for later generating `when_to_load`, evidence-aware routing conditions, and executable skill cards.

### 9. `load_condition_seed`

A short, generic seed condition for when this atom would be useful online. This is not the final `when_to_load`, but it should preserve the routing signal from the trace.

Rules:

- Describe the evidence state before loading this atom.
- Do not include case-specific object names.
- Do not include evidence discovered inside this atom.
- Make it observable from current agent history.

Examples:

- `"Load after user-facing latency is observed and pod/alert baseline does not explain the symptom."`
- `"Load after a failing downstream service has been localized and logs need to be checked for runtime errors."`
- `"Load after logs indicate latency without clear runtime errors and source code inspection is needed."`

### 10. `expected_evidence_output`

List 1-3 generic evidence outputs this atom is expected to produce. These should help later merge atoms and design executable skills.

Examples:

```yaml
expected_evidence_output:
  - "pod_health_status"
  - "failing_service"
  - "logs_clean_or_error_pattern"
```

### 11. `quality`

Evaluate the atom's execution quality **within its own diagnostic intent**. Choose one:

- `clean`: Actions are continuous and compact; logic is clear; decision is unambiguous; evidence fully supports the current judgment.
- `noisy`: The diagnostic intent is valuable, but execution has flaws such as redundant steps, slight detours, oversized boundary, or repeated checking. The core intent remains identifiable.
- `invalid`: Decision is based on faulty reasoning, evidence is critically missing, the atom is non-contiguous, or no meaningful diagnostic decision was formed. It cannot serve as positive material.

Decision flow:

1. Did the atom produce a clear diagnostic decision? If no, choose `invalid`.
2. Is the evidence sufficient and correct to support the decision? If no, choose `invalid`.
3. Is the atom chronological, non-overlapping, and step-contiguous? If no, choose `invalid`.
4. Is the execution compact, with no obvious redundancy or cross-intent mixing? Minor issues -> `noisy`; otherwise -> `clean`.

### 12. `quality_reason`

Briefly explain the scoring rationale, highlighting coherence, redundancy, evidence sufficiency, boundary correctness, and decision clarity.

### 13. `source_action`

List the original action sequence corresponding to this atom in execution order. Each item includes `step_id`, `action_name`, and `action_input`.

Rules:

- Include only diagnostic action steps, not final answer steps.
- Preserve original order.
- Do not include observations here; use `decision_evidence` for observation summaries.
- The listed steps must be contiguous with respect to this atom's boundary. If an intervening diagnostic step belongs to a different intent, split the atom.

---

## Output Format

Output a pure YAML object with top-level key `candidate_atoms`. Do not include any extra explanation.

```yaml
candidate_atoms:
  - anchor_id: "a1"
    anchor_name: "check_pod_alert_baseline"
    diagnostic_intent: "Verify whether the cluster has obvious pod-level or alert-level health anomalies."
    precondition_summary: "Symptom: user-facing latency; no prior diagnostic evidence."
    precondition_evidence:
      - step_id: "question"
        evidence: "The user reports user-facing latency."
    action_summary: "Check pod readiness and current alerts to determine whether infrastructure-level health issues explain the symptom."
    decision_made: "Excluded pod-level and alert-level anomalies; redirect to application-level investigation."
    decision_evidence:
      - step_id: 1
        evidence: "All pods are Running and Ready."
      - step_id: 2
        evidence: "No relevant active alerts explain the latency."
    load_condition_seed: "Load when a user-facing symptom is reported and no baseline cluster health evidence has been collected yet."
    expected_evidence_output:
      - "pod_health_status"
      - "active_alerts"
    quality: "clean"
    quality_reason: "The actions are contiguous, compact, and jointly answer the baseline health question with sufficient evidence."
    source_action:
      - step_id: 1
        action_name: "GetResources"
        action_input:
          resource_type: "pods"
          namespace: "boutique"
      - step_id: 2
        action_name: "GetAlerts"
        action_input:
          namespace: "boutique"

  - anchor_id: "a2"
    anchor_name: "compare_service_selector_labels"
    diagnostic_intent: "Verify whether the target Service selector matches the actual Pod labels."
    precondition_summary: "Pod-level health is normal; the investigation has moved to Service routing consistency."
    precondition_evidence:
      - step_id: 1
        evidence: "All pods are Running and Ready."
    action_summary: "Retrieve Service selector information and matching Pod labels, then compare the two sides for consistency."
    decision_made: "Confirmed Service selector does not match Pod labels; root cause is service_selector_mismatch; diagnosis complete."
    decision_evidence:
      - step_id: 3
        evidence: "The Service selector uses a label that does not match the target Pods."
      - step_id: 4
        evidence: "The Pods expose a different label value than the Service selector expects."
    load_condition_seed: "Load after Service-layer routing is suspected and the agent needs to verify selector-to-label consistency."
    expected_evidence_output:
      - "service_selector"
      - "pod_labels"
      - "selector_label_consistency"
    quality: "clean"
    quality_reason: "The actions are contiguous and directly compare both sides needed to confirm the mismatch."
    source_action:
      - step_id: 3
        action_name: "GetResources"
        action_input:
          resource_type: "services"
          namespace: "boutique"
          output_wide: true
      - step_id: 4
        action_name: "GetResources"
        action_input:
          resource_type: "pods"
          namespace: "boutique"
          label_selector: "app=<target-service>"
          show_labels: true
```

---

## Negative Example: Non-Contiguous Grouping

The following split is invalid because atom `a3` uses step 6 and step 8 while step 7 belongs to a different atom. This breaks chronological contiguity and will corrupt transition statistics.

```yaml
# BAD: non-contiguous and interleaved atoms
candidate_atoms:
  - anchor_id: "a3"
    anchor_name: "inspect_deployment_failure_reason"
    source_action:
      - step_id: 6
        action_name: "GetAppYAML"
      - step_id: 8
        action_name: "DescribeResource"

  - anchor_id: "a4"
    anchor_name: "verify_service_account_mismatch"
    source_action:
      - step_id: 7
        action_name: "GetResources"
      - step_id: 9
        action_name: "GetResources"
```

Correct handling: preserve actual order and split into contiguous segments. If the agent jumps between intents, reflect that jump in the atom sequence and mark noisy atoms when needed.

```yaml
candidate_atoms:
  - anchor_id: "a3"
    anchor_name: "inspect_deployment_config"
    diagnostic_intent: "Inspect whether the localized deployment configuration contains clues explaining why pods are not created."
    precondition_summary: "A failing deployment has been localized."
    precondition_evidence:
      - step_id: 5
        evidence: "The previous step localized the issue to a deployment with unavailable replicas."
    action_summary: "Retrieve deployment configuration to inspect service account and pod template settings."
    decision_made: "Suspected a ServiceAccount-related issue; further verification is needed."
    decision_evidence:
      - step_id: 6
        evidence: "Deployment configuration references a specific ServiceAccount."
    load_condition_seed: "Load after a failing deployment is localized and its configuration needs inspection."
    expected_evidence_output:
      - "deployment_config_clue"
      - "referenced_service_account"
    quality: "clean"
    quality_reason: "Single contiguous action with a clear configuration-inspection intent."
    source_action:
      - step_id: 6
        action_name: "GetAppYAML"

  - anchor_id: "a4"
    anchor_name: "verify_service_account_exists"
    diagnostic_intent: "Verify whether the ServiceAccount referenced by the workload exists in the namespace."
    precondition_summary: "Deployment configuration references a ServiceAccount that may explain pod creation failure."
    precondition_evidence:
      - step_id: 6
        evidence: "Deployment configuration references a specific ServiceAccount."
    action_summary: "Check whether the referenced ServiceAccount exists."
    decision_made: "Suspected the referenced ServiceAccount may be missing; further evidence is needed because events have not been inspected."
    decision_evidence:
      - step_id: 7
        evidence: "The referenced ServiceAccount was not found in the direct lookup."
    load_condition_seed: "Load after a workload references a ServiceAccount and the agent needs to verify whether it exists."
    expected_evidence_output:
      - "service_account_existence"
    quality: "clean"
    quality_reason: "Single contiguous verification action with a clear decision, but not final confirmation."
    source_action:
      - step_id: 7
        action_name: "GetResources"

  - anchor_id: "a5"
    anchor_name: "inspect_deployment_failure_events"
    diagnostic_intent: "Inspect deployment events to determine the concrete failure reason."
    precondition_summary: "Deployment configuration suggests a possible ServiceAccount issue, but failure events have not been inspected."
    precondition_evidence:
      - step_id: 6
        evidence: "Deployment configuration references a specific ServiceAccount."
      - step_id: 7
        evidence: "The referenced ServiceAccount was not found in direct lookup."
    action_summary: "Describe the deployment to inspect ReplicaFailure conditions and event messages."
    decision_made: "Localized to ServiceAccount not found in deployment events; redirect to confirm the exact ServiceAccount mismatch."
    decision_evidence:
      - step_id: 8
        evidence: "Deployment events report that the referenced ServiceAccount was not found."
    load_condition_seed: "Load after a deployment-level issue is localized and events are needed to identify the concrete failure reason."
    expected_evidence_output:
      - "deployment_failure_event"
      - "missing_service_account_signal"
    quality: "clean"
    quality_reason: "Single contiguous event-inspection action that strengthens the suspected cause."
    source_action:
      - step_id: 8
        action_name: "DescribeResource"

  - anchor_id: "a6"
    anchor_name: "confirm_service_account_mismatch"
    diagnostic_intent: "Confirm whether the referenced ServiceAccount is missing while a similarly named account exists."
    precondition_summary: "Deployment events report a missing ServiceAccount; direct lookup also failed."
    precondition_evidence:
      - step_id: 7
        evidence: "The referenced ServiceAccount was not found in direct lookup."
      - step_id: 8
        evidence: "Deployment events report that the referenced ServiceAccount was not found."
    action_summary: "List ServiceAccounts to compare the referenced name with existing accounts and confirm the mismatch."
    decision_made: "Confirmed the referenced ServiceAccount is missing while a similarly named account exists; root cause is missing_service_account; diagnosis complete."
    decision_evidence:
      - step_id: 9
        evidence: "Existing ServiceAccounts do not include the exact referenced name but include a similar intended account."
    load_condition_seed: "Load after events indicate a missing ServiceAccount and the agent needs decisive confirmation by comparing existing accounts."
    expected_evidence_output:
      - "referenced_service_account"
      - "existing_service_accounts"
      - "service_account_mismatch_confirmed"
    quality: "clean"
    quality_reason: "The final contiguous action provides decisive confirmation for the suspected root cause."
    source_action:
      - step_id: 9
        action_name: "GetResources"
```

---

## Final Checklist Before Output

Before returning YAML, verify:

1. Every original diagnostic action step belongs to at most one atom.
2. Every atom is chronological and step-contiguous.
3. Atom boundaries change only when diagnostic intent changes.
4. `precondition_summary` and `precondition_evidence` contain only information available before the atom.
5. `decision_made` and `decision_evidence` are supported by the atom's own observations.
6. The output includes intermediate localization and exclusion atoms, not only the final confirmation atom.
7. No atom has been reordered, repaired, or idealized beyond what the trace actually did.
