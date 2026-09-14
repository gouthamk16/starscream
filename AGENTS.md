## Hard rules

Before touching any file, check: is the task unambiguous, and is it small (< 3 steps, no architectural decision, single file/module)? If both, proceed. If either is false, stop and write a Spec first — state assumptions explicitly, and if multiple interpretations exist, surface them instead of picking silently.

- Bug with clear, reproducible symptoms → fix autonomously: find the root cause, fix it, verify.
- "Add X" / "change Y" without an exact spec → research the existing code first, propose an approach, wait for go-ahead.
- Vague intent ("make it better," "improve the pipeline") → ask, don't guess and edit.
- Never claim what code does without reading it first. Never speculate about a schema, an API shape, or a model's behavior — check.
- Research before design, not from memory. Before proposing a design or plan for anything non-trivial, read the actual current docs for every library, API, model, or service it depends on — don't rely on training-data priors, which go stale. Lay out the real alternatives (not just the first one that comes to mind) with their actual trade-offs, and recommend one with a reason. If a claim in a design is knowable by reading something, read it before writing the claim down.

## Execution

- Turn tasks into verifiable goals before starting: "fix the bug" → reproduce it (a failing test or a concrete input), then make it pass. "Add validation" → write the cases it should reject, then make them fail correctly.
- Never mark a task done without proving it: run the tests, run the eval harness if retrieval touched, show the output. Ask whether a senior engineer reviewing this would approve it as-is.
- Match existing style and structure in a file you're editing even if you'd choose differently. Don't refactor adjacent code that isn't part of the task. Every changed line should trace back to the task at hand.
- No temporary fixes for root causes you understand. If you don't have time to fix it right, say so explicitly and log it as a Task — don't paper over it.

## Code standards

- Simplest correct solution over the extensible one. A function earns its existence by being reused or by making the code clearer — not by anticipating future need.
- No comments that restate what the code does. Comment only the non-obvious: why a threshold is what it is, a workaround for a specific library bug, an invariant that isn't visible locally.
- Files under ~300 lines; if a module is growing past that, it's usually doing two things — split it.
- Functions under ~30 lines. If a function is longer, it's probably doing more than one job.
- Every output, API request/response, and DB row that crosses a module boundary is a typed model not a dict or a loose object.
- Every call that can fail (network, DB, subprocess, model inference) has explicit error handling at the point where the failure is actionable — not a blanket try/except three layers up.
- Duplicated logic (3+ occurrences) gets extracted; 2 occurrences usually don't yet.
- Clean imports at module top level. Exception: heavy ML model imports (torch, transformers, whisper) may be deferred into the function that uses them if it measurably speeds up CLI/API startup — note why inline if you do this.
- No one-time/throwaway scripts committed to the repo. 