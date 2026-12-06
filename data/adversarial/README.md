# Hand-Authored Adversarial Split

Adversarial evaluation records live in this directory as:

- `adversarial_calls.jsonl`: `ConversationRecord` JSON lines (matching `src/vocalai/domain/models.py`).
- `adversarial_labels.jsonl`: `CallLabel` JSON lines (matching `src/vocalai/datagen/generator.py`).

When both files are present, `make eval` (`python -m vocalai.eval`) evaluates and reports this split separately in `reports/eval_report.md` and `reports/eval_report.json`.
