# Open design questions

These directions require further design and measurement. Current controls are
documented in the [conversation guide](personal-conversation.md).

## Retrieval over long histories

- Compare bounded retrieval depths and early stopping on vague questions,
  implicit references, corrections and changing plans. Record which source
  made it into the final prompt and whether the answer used it correctly.
- Keep semantic history opt-in while testing paraphrases, ordering, dates and
  source attribution. Compare lexical, semantic and hybrid candidates with
  the same reader, budgets and source permissions.
- Evaluate temporal and entity indexes against exact source text. Preserve
  uncertainty, especially when two people have the same name or an assistant
  proposed an interpretation that the user later corrected.
- Explore directory-specific evidence selection for Org notes, Markdown,
  source code and mixed collections. Retain explicit indexing consent and
  source-level checks for every mode.

## Projects and data lifecycle

Automatic sharing starts off. Before changing that default, measure both
cross-project continuity and retention of local detail. Include isolation,
corrections, deletion, old archives, crash recovery and the cost of backfill.
A navigation pin, an archive flag and a choice to exclude a chat from recall
need separate semantics.

Explore richer browsing of imported branches and image search. Preserve
originals and distinguish generated descriptions from evidence in the image.
Any model-based reprocessing needs explicit scope, bounded jobs, visible
progress and checkpoints.

## Local integrations

Measure latency, resource costs and source fidelity together before changing
model routing. Keep model service operation, audio devices and remote
authentication in the deployment. Proposals for engineering workflows,
new tool permissions or externally supplied databases require a separate
review of authority, recovery and provenance.
