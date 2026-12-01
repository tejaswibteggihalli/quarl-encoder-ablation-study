# Result artifact classifications

- `verified/` contains standalone result JSONs with run metadata and completed
  benchmark stages.
- `smoke-tests/` contains pipeline checks only; these are not study results.
- `unverified/` contains notebook-only or legacy evidence whose provenance or
  comparability is incomplete. Do not pool it with verified runs.

Model checkpoints and raw notebook execution outputs are omitted. The notebook
with QGIN seed-2 output remains on the original local system; its SHA-256 is
recorded in the evidence JSON.
