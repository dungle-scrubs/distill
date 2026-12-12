# Processing rules

| Rule | Regression test |
| --- | --- |
| An exhausted chain produces no model readings. A selected reader's empty result cannot satisfy a later request. | [Local, YouTube and X cache tests](../../tests/test_cache_before_capability.py) |
| Conflicting numbers prevent corroboration. Retained readings keep their assessment. | [Grounding](../../tests/test_grounding.py) and [filtered view](../../tests/test_filtered_view.py) |
| A seek must produce a fresh nonempty image. | [Frame selection](../../tests/test_frame_selection.py) |
| Probes use the resolved timeout and a model-only override keeps the configured address. | [Vision settings](../../tests/test_local_vision.py) |
| Batches require an explicit path for directories, report truncation, check child IDs before work and keep stdout clean without stderr. | [Batch limits and progress](../../tests/test_batch_limits.py) |
