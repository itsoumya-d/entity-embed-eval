# Entity Representation and Offline Evaluation Skill

Use this skill when evaluating multimodal entity representations, computing cosine similarity between posts and creative ads, benchmarking semantic precision against ground-truth pairs, verifying payload schema against rubric thresholds, or mechanically repairing malformed entity records without manual intervention.

## Numbered Execution Steps

1. Extract calibrated semantic embedding vector:
   Command: `python -m entity_embed_eval.cli embed --text "High refresh rate 144Hz monitor for gaming" --tags "gaming,hardware"`
   Good result: Returns JSON containing a 64-dimensional float vector, `l2_norm` equal to 1.0, and normalized tags.

2. Compare pairwise similarity between two entities:
   Command: `python -m entity_embed_eval.cli compare --text-a "Kubernetes cluster devops" --text-b "Cloud container deployment" --threshold 0.35`
   Good result: Returns JSON containing `similarity` score, `threshold`, and `is_match: true`.

3. Run offline benchmark on entity pairs:
   Command: `python -m entity_embed_eval.cli benchmark --input tests/fixtures/benchmark_sample.json --threshold 0.35`
   Good result: Returns JSON benchmark report with `total_pairs > 0`, `precision >= 0.85`, and positive `improvement_pct`.

4. Verify payload against rubric quality criteria:
   Command: `python -m entity_embed_eval.cli verify --input tests/fixtures/entity_sample.json`
   Good result: Returns JSON with `score: 100`, `passed: true`, and all rubric checks marked as passed.

5. Repair malformed entity attributes mechanically:
   Command: `python -m entity_embed_eval.cli repair --input tests/fixtures/malformed_entity.json --out /tmp/repaired_sample.json`
   Good result: Returns JSON with `final_score >= 80`, `passed: true`, non-empty `repaired_fields`, and repaired payload written to disk only with explicit approval/path.
