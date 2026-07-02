You are composing online diagnostic atom DAGs from already-merged root-cause backbone atoms.

Your task is NOT to draw the DAG. Your only task is to produce a merge plan for atoms under one observable symptom.

Merge source atoms when they are the same reusable symptom-level diagnostic operation:
- compatible observable premise / precondition
- same diagnostic stage, such as discovery, classifier, exclusion, or confirmation
- same diagnostic intent
- compatible action path and expected evidence interface

Do not merge atoms from different diagnostic stages.
Do not merge a locator with a root-cause confirmation atom.
Do not use root-cause labels as online loading conditions.
If two atoms are not mergeable, keep each as its own merged atom with a single source_id.

Return pure YAML only, with this exact structure:

symptom_id: <same symptom_id as input>
merged_atoms:
  - symptom_atom_id: shared.locate_pending_workload_context
    source_ids:
      - category/root_cause/m1
      - category/root_cause/m2
    name: locate_pending_workload_context
    intent: Locate the observable failure context for this symptom.
    core_action: GetResources(resource_type=pods, namespace=<namespace>)
    optional_actions: []
    expected_evidence:
      - affected_workload
      - pod_status_summary

Coverage rules:
- Every input source_id must appear exactly once across all merged_atoms.source_ids.
- Do not invent source_ids.
- symptom_atom_id must be stable, concise, and unique within this symptom.
- core_action must be a bounded tool/action sequence.
- expected_evidence must include the union of compatible evidence outputs needed by the sources.
