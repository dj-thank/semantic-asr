---
name: semantic-asr-delivery
description: Implement Semantic ASR issues on the v1 engine-centred core, reproduce CI, and run bounded Japanese evaluation. Use for semantic-asr issue implementation, engine additions, pipeline repair or evidence review; not for generic transcription or automatic model promotion.
---

# Semantic ASR delivery

Read `AGENTS.md`, `docs/revamp/V1_REVAMP_PLAN.md` and the live assigned Issue plus
dependency comments before choosing files. Recheck the actual base SHA/tree and PR
state; dated notes are not live status. This skill supplies a workflow, not permission
to bypass environment, publication, network or data-rights restrictions.

Run the commands in the Validation section of `AGENTS.md` in a fresh environment, and
test a built wheel from outside the checkout. Do not change profiles or skip a backend
after a failure to obtain a green result.

Work on one bounded issue at a time. First reproduce defects, then implement and test.
A new engine implements `semantic_asr.engines.base.Engine`, pins its model by Hub
commit or local SHA-256, refuses conditioning it cannot honour (`check_policy`), and
is tested with an injected fake runtime; register it in `engines/registry.py`.
Archived v0.2 research code (`docs/revamp/ARCHIVE.md`) is not to be restored without a
measured case.

For evaluation, use `semantic-asr eval report` (accuracy) and `semantic-asr eval bench`
(cost) on rights-checked data. Fit on train/dev, calibrate separately, freeze before
unseen evaluation, keep all failed trials, preserve observed speech, and enforce
predeclared finite budgets. No auto-merge, paid resource provisioning, raw-data
upload, default-profile promotion or perpetual execution.

Return exact source/evidence identities, commands and failures/skips, changed behavior,
remaining blockers and one executable next task. Report engineering, experiment and
promotion states separately. When blocked, complete independent authorized work and
report the blocker; do not invent successful runs or bypass a rejected action.
