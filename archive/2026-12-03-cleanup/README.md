# Archived prototypes and canceled experiments

These files were moved out of the active project on December 3, 2026. Nothing in
this archive is an active dataset, current model evaluation, or job entry point.
No saved scientific result was deleted.

The archive contains the two superseded prototype datasets and their builders
and tests, initial mixed-benchmark research, smoke results and logs for the four
canceled models, the specialized OLMo 32B Think runner, and preliminary CPU probe
validation metadata. `before_cleanup/` preserves the original operational files
and README that were edited during cleanup.

`manifest.json` records every original path, archive path, byte count, and SHA-256
checksum. It also records checksums for the active files protected during cleanup.
To restore an archived file, copy it back to its recorded original path after
checking that the destination has no newer work. Historical scripts and tests
expect their original project layout; do not execute them directly from here.

The active evaluation protocol configuration and historical submission ledgers
remain at their original paths. Their references to canceled models are historical
provenance. New submissions and continuations use `configs/active_models.json`,
which contains only OLMo 7B base, Qwen3.5-9B, and Inkling.
