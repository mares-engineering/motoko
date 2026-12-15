# Longitudinal memory evaluation

`motoko memory-eval` is a local, text-only instrument for measuring source
preservation, retrieval, prompt inclusion, reader use and grounding separately.
It adds no dependencies, cloud inference, background daemon or telemetry.
The instrument measures behavior on its selected datasets.

## Existing pipeline and reuse

The executable composes `motoko_core` services. The current default is
`general-v1`; `legacy` is still available. `tests/motoko_eval.py` includes explicit
legacy-profile study/dossier controls. `tests/motoko_recall_quality.py`,
`recall_eval.py`, `retrieval_eval_fixtures`, `run_retrieval_eval`, and
`score_retrieval_observation` remain deterministic document-grounding gates.
They do not measure the live default reader.

The new instrument reuses these current native components:

| Stage | Implementation actually exercised |
| --- | --- |
| Batch conversation import | `chatgpt_import.open_export/import_conversation`, using evaluator-created text-only exports |
| Incremental session replay | `conversations.make_conversation_record`, `episodic_history.save_history_snapshot` |
| Lossless history and reload | Canonical SQLite archive, `load_history_snapshot`, current-version reads |
| Compaction | `conversation_runtime.fresh_window`; repeated cycles, no invented summarizer |
| Index maintenance | Bounded `maintain_history_search` pages until explicit completion |
| Normal preparation | Facade `prepare_chat_messages`, current governor, active `general-v1` planner, evidence services and source revalidation |
| History evidence | Native lexical ranking, metadata/temporal filters, neighbor expansion and packing |
| Document evidence | Existing `synthetic_retrieval_eval_index` chunk construction, native artifact projection, DocumentEvidence/HRAG and packing |
| Reader transport | Existing `experiments.personal_transport.LocalModel`, approved local Unix route, native request policy and shared residency lease |
| Deletion | `delete_conversation_and_artifacts`; missing/deleted archives cannot fall back |
| Source correction | Canonical message-version replacement, reviewed-note receipt invalidation, incremental reindex and process restart controls |

The worker observes service inputs/outputs without changing ranking rules.
CPU integration supplies a query-only scripted planner and **does not generate
answers**. Live mode replaces that callback with the approved local model.
Normal preparation retains production policy and receives an additional shared
citation instruction. No-memory and gold use that same reader and citation
instruction, but deliberately lack the full Motoko bootstrap. This prompt
difference is recorded; these are diagnostic baselines, not identical prompts.

Raw history is distinguishable from assistant dialogue. The native source policy
labels assistant assertions as unverified. The active profile's fresh-window
operation is deterministic and lossless; it does not produce an LLM summary.
The question runner does not perform automatic heavy working-state synthesis.
The separate `formation` track exercises the native after-answer queue,
working-state synthesis and explicit dossier creation/rebuild. Durable memory
proposals remain unapproved; profile generation and OS scheduler timing are not
evaluated. Scripted lifecycle controls remain distinct from live formation.

## Privacy boundary

The CLI dispatches before importing the Motoko facade. Each worker starts with
Python `-I -S -B`, an explicit environment allowlist, a private home, configuration,
state, cache, temporary directory, runtime directory and document allowlist.
No parent `MOTOKO_*`, Python path, proxy, key or credential variable is inherited.
No personal configuration/profile/allowdirs file is consulted. The parent reads
only explicitly supplied fixtures and the explicitly selected routing catalog.
Live inference uses an explicitly supplied shared lease directory: only lock
coordination, never conversation or model-slot inspection.
Repository fixture files, evaluator answer-key/scoring modules and documentation
are also blocked in workers, so an accidental self-code lookup cannot read the
answer key. Sibling run directories are outside the worker's source authority.

A pre-import Python audit guard denies filesystem reads outside the evaluation
root, repository code and Python installation; writes must stay in evaluation
state. Directory descriptors needed for durable ancestor fsync are allowed, but
ancestor directory enumeration is not. Worker subprocesses and network access
are denied. SQLite connections are checked. This is defense in depth for trusted
stdlib/application code, **not an OS sandbox against arbitrary native code**.
Tests use synthetic forbidden directories and canaries; they never inspect real
production directories to check isolation.

The ingestion whitelist includes only source IDs, session IDs, roles, report
times and text. Questions, ledgers, answers, evidence labels, benchmark
`has_answer` flags and rubrics never enter ingestion. Only the current query is
sent later. Gold mode sends supporting raw passages, not answers. Answer turns
are never saved back into the source conversation. Each question starts with a
fresh worker and native snapshot; repeated questions cannot solve one another.

Independent scenarios have independent state roots. Intermediate questions get
only sources available at that checkpoint and report time. A source/config/code
hash identifies each checkpoint. Changed sources or settings use new state;
missing history fails rather than reconstructing from ambient state. Resume
requires an identical manifest and retains failed attempts. No downloaded content
is executed or extracted as an archive. Downloads are explicit, HTTPS-only,
bounded, checksummed, and separately cached.

## Commands

Run commands from the repository through `nix develop --command python3 motoko`.
An installed `motoko` accepts the same subcommands. Use a dedicated local
`EVAL_ROOT`; avoid any production Motoko directory.

```sh
nix develop --command python3 motoko memory-eval self-test
nix develop --command python3 motoko memory-eval validate
nix develop --command python3 motoko memory-eval validate tests/fixtures/memory_eval/smoke.json

export EVAL_ROOT=/tmp/motoko-evaluation
nix develop --command python3 motoko memory-eval run \
  --output "$EVAL_ROOT/cpu" --split all --modes normal
nix develop --command python3 motoko memory-eval generate \
  --output "$EVAL_ROOT/fiction.json" --seed 731 --scenarios 40 --scale small

# Supply approved catalog, route and shared coordination directory explicitly.
nix develop --command python3 motoko memory-eval run \
  --fixtures "$EVAL_ROOT/fiction.json" --output "$EVAL_ROOT/live-dev" \
  --live --catalog "$MODEL_CATALOG" --route "$MODEL_ROUTE" \
  --coordination-dir "$MODEL_COORDINATION_DIR" \
  --max-calls 200 --max-input-tokens 4000000 --max-output-tokens 160000 \
  --max-seconds 1800 --timeout 120 --answer-tokens 768

# Chronological ingestion, repeated fresh windows and a real process restart.
nix develop --command python3 motoko memory-eval run \
  --output "$EVAL_ROOT/replay" --ingestion replay --compact-every 2 --restart \
  --case corrected-plan --case historical-plan --case canceled-reinstated \
  --split all --modes normal
# Batch-import comparison: same sources/budgets, different ingestion path.
nix develop --command python3 motoko memory-eval run \
  --output "$EVAL_ROOT/import" --ingestion import --restart --modes normal

nix develop --command python3 motoko memory-eval compare \
  "$EVAL_ROOT/before" "$EVAL_ROOT/after" > "$EVAL_ROOT/comparison.json"
nix develop --command python3 motoko memory-eval inspect \
  "$EVAL_ROOT/live-dev/observations/next-day-delay-0--q1--normal--0.json"
nix develop --command python3 motoko memory-eval review-template \
  --run "$EVAL_ROOT/live-dev" --output "$EVAL_ROOT/reviews.jsonl"
# An independent human completes all checks or marks them not applicable.
nix develop --command python3 motoko memory-eval apply-reviews \
  --run "$EVAL_ROOT/live-dev" --reviews "$EVAL_ROOT/reviews.jsonl"
# Regrade saved answers after a scorer change; preserve the original results.
nix develop --command python3 motoko memory-eval rescore \
  --run "$EVAL_ROOT/live-dev" --output "$EVAL_ROOT/live-dev-regraded"
```

Native history citations resolve through the observation's full
conversation/message receipt and source-ID mapping, then must cover the required
visible evidence. Unknown references and wrong-realm references fail. JSON-quoted
history is checked against the decoded source text actually in the final prompt;
a selected receipt alone cannot establish context coverage. `rescore` does not call a model.

The default generator has 40 instances in 20 families and 126 questions.
Dataset `fictional-ledgers-v2` records Codex-assisted authorship, deterministic
ledger/arithmetic labels and pending independent human review. Its duration
gold passages explicitly retain the workshop event anchor; archived v1 baselines
are not silently relabeled. Exact span validation alone is not semantic proof.
Counterfactual pairs vary facts, entities and rendering; these are **twenty
template families, not forty independent templates**. All paraphrases and both
twins stay in one split. Five complete families are held out. Tune on `dev`.
For a frozen live evaluation, use a fresh seed, `--split heldout
--freeze-heldout`, a new output directory and explicit model budgets. The
manifest pins code/data/config hashes before any question. Once examined,
results are an exposed heldout run; do not call repeated tuning on them untouched.
Code changes during a run invalidate the active observation and stop the remaining
work. Paired comparisons reject different dataset checksums. Regrading preserves
the original pipeline identity and scores, recording a separate grader identity;
it must not be described as a model or retrieval improvement.

`--scale smoke|small|medium|stress` supplies approximately 0, 32k, 250k or 1M
source tokens **per independent scenario**. Counts are UTF-8-byte/4 estimates,
not model tokenizer counts. Start stress with `--scenarios 1`. Distinct
semantically adjacent distractors vary orders, objects, estimates, revisions and
interruptions. The corpus grows on disk; retrieval budgets do not grow with it.
`--context-tokens` explicitly changes the native governor; compare and report
that budget change. `--recall-mode auto|planner|off`, `--no-compaction`,
`--ingestion`, and `--repetitions` provide supported ablations. `off` here is the
general engine's query-only recall mode, **not the no-memory baseline**.

For a conversation fixture, `--ingestion project` creates one real conversation
per source session and a separate empty conversation for questions, all in one
named project. The fixture advances bounded CPU history maintenance before
querying. Use `--ingestion unassigned` for the same arrangement of separate
conversations without project membership. Use the same cases, context size,
answer cap, route, and mode across runs. `--ingestion replay` retains its existing
single-conversation baseline. Each run records its layout in the manifest.

Inference is serial. Cumulative calls, conservative input-token reservations,
output-token reservations, request time and run time are capped; reservations
include failures and resumed observations. Server-reported token usage is
separate and can be absent on failures. No token limit is inferred from a short
visible answer. Hidden reasoning is neither requested for diagnostics nor saved.
Client answer/slot caches are unused. The server's prefix cache is neither
inspected nor reset. Cache labels mean fresh process versus reused source state;
they do not claim a cold GPU or flushed OS page cache.

## Public tracks and permissions

```sh
nix develop --command python3 motoko memory-eval prepare-public longmemeval \
  --cache "$EVAL_ROOT/public" --output "$EVAL_ROOT/lme.json" --download --limit 8
nix develop --command python3 motoko memory-eval prepare-public locomo \
  --cache "$EVAL_ROOT/public" --output "$EVAL_ROOT/locomo.json" --download \
  --limit 2 --noncommercial
nix develop --command python3 motoko memory-eval prepare-public alice \
  --cache "$EVAL_ROOT/public" --output "$EVAL_ROOT/book.json" --download \
  --book-permission-basis 'Record the applicable jurisdiction and permission basis here'
nix develop --command python3 motoko memory-eval run --split public \
  --fixtures "$EVAL_ROOT/lme.json" --output "$EVAL_ROOT/lme-cpu" --modes normal
nix develop --command python3 motoko memory-eval run --split public \
  --fixtures "$EVAL_ROOT/book.json" --output "$EVAL_ROOT/book-live" --live \
  --catalog "$MODEL_CATALOG" --route "$MODEL_ROUTE" \
  --coordination-dir "$MODEL_COORDINATION_DIR"
```

Omit `--download` for offline reuse; a missing or changed cache fails closed.
The default per-download limit is 64 MiB. Manifests record source URL, pinned
release, edition, permissions, byte count, SHA-256 and UTC retrieval time.

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) describes session/turn
  evidence labels and an official cloud-judge protocol. This runner does not call
  that judge. The [original dataset card](https://huggingface.co/datasets/xiaowu0162/longmemeval)
  points to the [cleaned MIT-licensed release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned).
  The adapter starts with its smaller **oracle-history** file. These results do
  not measure full S/M distractor histories or reproduce official scores.
  `has_answer` stays solely in the answer key. Sources retain original session
  IDs and turn positions; unsupported annotation cases are excluded and counted.
  Original local dates remain explicit when timezones are unknown. The query's
  calendar value supplies a simulated UTC clock with its assumption recorded;
  this cannot support exact timezone arithmetic.
- [LoCoMo](https://github.com/snap-research/locomo) is under
  [CC-BY-NC-4.0](https://github.com/snap-research/locomo/blob/main/LICENSE.txt).
  Its adapter requires an explicit noncommercial declaration. Dialogue IDs,
  speakers, session boundaries and published dates survive. Human speakers are
  attributed user reports, not arbitrarily relabeled assistants. Image captions,
  URLs and pixels are omitted. Questions supported by image-bearing turns,
  adversarial category 5, and unresolved evidence IDs are excluded. Non-image
  references may still require human annotation review; automatic filtering
  cannot certify every question is visually independent.
- [Gutenberg ebook 11](https://www.gutenberg.org/ebooks/11) is the English
  *Alice's Adventures in Wonderland* edition updated June 26, 2025. The
  [permission conditions](https://www.gutenberg.org/policy/permission.html)
  distinguish US public domain from other jurisdictions. Keep a local permission
  basis in the manifest. Eight authored questions check actual full-text
  paragraphs, including combined evidence for the kitchen air and the pepper.
  Repeated phrase matches do not automatically become alternative evidence: the
  later bottle explicitly lacking a label is a negative control.
  The book's 817 paragraphs go through the **document** track, not conversation
  memory. Famous-book answers need no-memory comparison and citation checks.
- [NarrativeQA](https://github.com/google-deepmind/narrativeqa) provides document
  metadata, summaries and question/answer pairs. Its synopsis-derived questions
  are not silently treated as full-text evidence. No NarrativeQA score is claimed.

The common adapter contract is `(raw, limit) -> (scenarios, exclusions)` followed
by the same strict validator. Additional datasets need a license/provenance
entry, preserved source identifiers, independent evidence annotations, explicit
exclusion reasons and annotation-stripping tests. Downloaded corpora and normal
run artifacts are not committed.

## Scoring and inspection

Each run writes `manifest.json`, `fixtures.json`, per-question JSON observations,
`results.jsonl`, `report.json` and `summary.md`. Traces contain observed planner
operations, rewritten queries, hit scores/order, neighbors, selected receipts,
packing budgets, the final reader messages, answers and call costs. They contain
no hidden chain-of-thought. Output is private local data even when synthetic.

Evidence metrics include recall at 1/5/10, reciprocal rank, required-set coverage,
final-context coverage, source precision and wrong-episode inclusion. Retrieval
units are expanded source turns in hit order, center first; they are not the
entire internal posting pool. Full expected source text and its source label
must actually reach the prompt for context credit. Multi-hop coverage requires
all sources in one valid evidence set. An alternative complete set is accepted.
Wrong-episode inclusion is distinct from answering with the wrong episode.

Answer dimensions remain separate: fact assertions, attribution, chronology,
precision, abstention, provenance and grounding. Approximate conversions must
remain approximate and be labeled as conversions. Conflicting numeric values
cannot pass merely by mentioning the expected number. Exact-string matching is
not used for numbers, common number words, or listed semantic alternatives.
No-memory abstention is distinguished from false abstention despite adequate
evidence. Infrastructure errors have unknown reader/packing results, not passes.

`assertions-pass` means checked assertions passed, **not every free-text claim
was proved**. Missing unrecognized paraphrases can need review. Advice and
benchmark answers are `needs-review` when automatic evidence checks pass.
The independent human review format binds to the exact observation hash,
requires explicit checks, literal answer quotes and source IDs present in the
prompt, and records disagreement with automation. The model under test is not
its own judge. No optional model judge is implemented in v1.

Reports average questions within scenarios, then scenarios, rather than treating
paraphrases as independent samples. Comparisons show newly failing cases and
paired scenario bootstrap intervals only at ten or more scenarios; template
siblings remain correlated. p95 latency is withheld below twenty observations.
No flattering aggregate threshold overrides a privacy or precision regression.

Comparisons partition by track, split, mode, execution type and cache condition.
When several conditions are present, metrics live under `conditions` and the
top-level `dimensions` is empty: normal, gold and no-memory changes cannot cancel
each other. Repetition is part of observation identity, so multiple warm runs
remain represented within their scenario instead of overwriting one another.
Duplicate identities are rejected. Saved answers and assertion scores are not
changed by comparison.

## Extending a sanitized regression

Add fictional source records and a question to a fixture, or a new ledger family
to `corpus.py`. Record roles, report/event times, explicit authority and updates;
name stable turns rather than internal chunks. Define complete evidence sets,
exact supporting spans, semantic fact variants, precision and forbidden claims.
Run `validate`, then add a failing scorer control and a native observation. Keep
all variants in the same split. Use fictional examples in shared fixtures.

The inspectable structural schema is
`tests/fixtures/memory_eval/schema.json`; `schema.py` implements additional
cross-reference and chronology checks without a schema dependency. Fixture and
result version changes are explicit: incompatible v1 artifacts are rejected;
re-render synthetic ledgers or rerun the pinned public adapter into a new run.
There is no production artifact-schema change or migration in this work.

Remaining evaluation gaps are emitted in every report: model-based memory,
dossier and working-state formation; actual embedding/reranker ablations;
native model-based document indexing; retention tiers; full LongMemEval S/M;
more narrative books and annotation review; calibrated general semantic grading.
These gaps must not be inferred as passing from native retrieval or scorer tests.

## Derived-memory formation lifecycle

```bash
nix develop --command python3 motoko memory-eval formation \
  --output evaluation-runs/formation/fresh --seed 87341 --scenarios 2 \
  --catalog "$CATALOG" --route "$IQ3_S_ROUTE" --coordination-dir "$LEASE_DIR" \
  --helper-tokens 8192 --max-calls 16 --max-input-tokens 500000 \
  --max-output-tokens 131072 --max-seconds 600 --timeout 120
```

This uses fresh synthetic ledgers. An initial accepted plan and a later correction
enter native user/completed-turn publication. A pending job survives restart;
maintenance runs once at each checkpoint, without sleeps or a daemon. The native
working-state helper uses temperature .2 and low reasoning; dossier generation
uses .2 and disabled reasoning. The approved catalog route supplies all calls.
Actual per-call settings, output caps, reservations and server token usage are
recorded; a smaller helper cap is an explicitly budgeted variant. No hidden
reasoning is retained. Dossiers are explicitly built, then rebuilt after the
correction. This does not claim autonomous dossier creation was tested.

Two sets of three compactions and two further process restarts check persistence.
Source replacement, bounded reindexing, and deletion test derived-artifact
invalidation. Drafts and proposals are never promoted into reviewed facts.
Reports include source receipts, generated text, each operation and per-check
outcomes. Unrun checks are null. Merely containing a current value does not prove
that the surrounding summary respects chronology, so successful structural
checks still require independent review (`needs-review`). Normal report/JSONL and
comparison commands work on this separate track. Runs require a fresh output
directory; a failed measurement remains inspectable rather than being retried.

Evaluation-native message/window IDs use a source-seeded UUID sequence persisted
inside isolated state. A fixed corpus therefore retains identical source/window
identities across matched fresh runs and process restart. This changes only the
worker's ID factory, not production identity generation or source contents.
The manifest records `native_id_policy`. Model/server scheduling and caches can
still introduce variation. Comparisons reject different semantic grader versions;
rescore both saved runs before comparing a grader change.

The optional `run --repair-repeated-plans` ablation sends one bounded repair
feedback message when a plan repeats earlier operations. Default operation keeps
the original stop behavior. This option is experimental.

Semantic grader v5 handles explicit day/hour identities and defers scoped unrelated-number
contrasts to review. Use `memory-eval rescore` on both runs before comparing old
results; raw answers are preserved and no inference is repeated. Formation adds
a narrow unsupported-past-action control and saves transport accounting even if
interrupted before completing a lifecycle. Neither control certifies all prose.

## Comparing personal memory across projects

Use `--ingestion multi-project` for `memory-eval-v2`. The built-in
`tests/fixtures/memory_eval/multi-project.json` supplies fictional projects,
session memberships, a separate target and lifecycle operations. The
worker receives only source material, structural data and native operations
before the query. The answer key stays with the grader. Each trial gets a
fresh isolated state. A restart reloads the durable state after maintenance
and the prescribed changes. This exercises the actual general engine.

| Condition | Preparation |
| --- | --- |
| `compatibility` | Native projects with automatic sharing disabled. |
| `shared-episodes` | Adopt sharing and drain light routing work. |
| `shared-background` | Also run native structured formation with a live local route. |
| `none` | Reader without the memory evidence. |
| `gold` | Reader with annotated original support for diagnosis only. |

Run these commands from the repository with a private empty evaluation root.

```bash
nix develop --command python3 -B motoko memory-eval validate tests/fixtures/memory_eval/multi-project.json
for path in one-shot tools planner
do
  nix develop --command python3 -B motoko memory-eval run \
    --ingestion multi-project --output "$EVAL_ROOT/paired-$path" \
    --modes compatibility shared-episodes --split all --restart \
    --context-tokens 16384 --recall-mode "$path"
done
```

The CPU conditions check real prompt construction with scripted planning.
Invoking shared background without live formation records an unevaluated
condition and exits unsuccessfully. Inspect the reasons and individual source
spans even when the process succeeds. For saturation, add
`--distractor-projects 0`, `10`, `100` or `1000` to a separate run of
`--case dev-local-chain --questions 1`. Measure ingestion and maintenance
separately from preparation. Repetitions rotate the condition order.
For adoption and rollback controls, see the
[shared personal memory guide](personal-conversation.md#shared-personal-memory).
