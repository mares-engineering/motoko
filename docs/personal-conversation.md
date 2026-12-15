# Conversation, recall and working notes

General conversation is the default. It combines recent turns, selected history,
document HRAG, reviewed memory and source-checked working notes. See
[migration and recovery](#migration-bounds-and-recovery) for older chats.

Engineering skills are disabled for Motoko's current personal-conversation role.
The four built-in codebase, retrieval-maintenance, refactoring and agentic-review
procedures remain inspectable under `/skills`, marked `disabled: engineering`,
but cannot enter chat context or activate code retrieval. Saved skills marked
`codebase`, `self-improvement`, `engineering` or `coding`, or declaring a
code-intelligence handler/effect, follow the same policy. Existing personal
procedures, Org retrieval and memory remain available; no saved skill or memory
is deleted. Skill restore and pinning do not override this policy.

Start with `motoko chat` or `motoko chat --profile general`. `/recall off` selects
the legacy context engine for that conversation; `/recall on` restores the
general engine. `--profile legacy` chooses the same baseline for a new chat.
These settings survive resume. `/new` carries the engine and semantic-history
preference forward; an explicitly selected history source group also persists.
The former personal-profile command names have been removed.

Every answer receives a fresh host-clock snapshot after context preparation,
including the local UTC offset and UTC time. The evidence planner also receives
the current clock so it can resolve relative dates before searching. Prompt
metadata distinguishes the latest user turn (normally the current question),
the preceding user turn, and the latest assistant turn in the active window.
Original imported event times remain distinct from import/save times; missing
or timezone-less timestamps are reported as unknown. Earlier windows remain
searchable. No saved-message rewrite or migration is needed.

A compact timeline in the system prompt dates each message actually included
in the active context. Relative dates in an older turn refer to that turn's
recorded time; a message timestamp does not necessarily date the events it
describes. These dates are ordinary prompt text. Internal timestamp and
provenance fields stay out of the model API's message objects, including on
strict endpoints. Saved text and original timestamps remain unchanged.

## Chat projects

Open `/resume` to browse named projects followed by unassigned conversations.
Projects appear most recently edited first. A project edit or newer member chat moves it up. Existing projects use their latest recorded chat activity until their next project edit. Open a project to see its chats. Choose **Rename project…** there and enter the
display name. In the line-oriented browser, use `:rename NAME` inside the project.
The ID stays the same across renames. Two projects may share a display name.

| What you want to do | Command |
| --- | --- |
| List projects and their IDs | `/projects` or `/projects 2` |
| Create a project | `/project create Field notes` |
| Start a chat in a particular project | `/new --project PROJECT_ID Trip planning` |
| Start another chat in the open project | `/new Trip planning` |
| Start a loose chat | `/new --unassigned Trip planning` |
| Rename the open chat’s project | `/project rename Summer trip` |
| Rename by stable ID | `/project rename PROJECT_ID Summer trip` |
| Move the open chat, or another exact chat | `/project move PROJECT_ID` or `/project move CHAT_ID PROJECT_ID` |
| Remove a chat from its project | `/project remove` or `/project remove CHAT_ID` |
| Inspect the open project | `/project show` |
| Replace shared guidance | `/project instructions PROJECT_ID Use metric units.` |
| Share or detach a source | `/project add-source PROJECT_ID file PATH` or `/project remove-source PROJECT_ID file PATH` |

Shared source kinds are `file`, `index`, `topic` and `dossier`. The latter three
take an exact saved ID. File access uses the normal path allowlist. Selecting
a folder leaves the open chat’s membership intact. The chat’s own attachments
remain private to that selection unless explicitly shared. A project can be
created before any of its chats. To delete one, move its members out and use
`/project delete PROJECT_ID yes`. The private registry retains the retired
owner record for its publications.

Project chats use the general conversation engine. They can draw on the
project’s shared instructions, selected evidence and reviewed realm knowledge.
A sibling’s raw turns compete for the existing evidence budget. CPU maintenance
builds the navigation and search metadata incrementally. A new or restored
archive can become visible in the list before all its turns are searchable.
When the planner finds a clue in one chat, it can use that clue in a later
history search to find another chat in the same project. For example, an
initial search for an experiment might find its codename. A search for that
codename can then locate the decision recorded in another conversation.
Both searches draw on the same per-answer recall budget.
New reviewed memories default to the active project. Use
`/remember --realm TEXT` for a deliberate realm-wide publication.
`/remember --realm --from MEMORY_ID` publishes a reviewed project memory with
its source evidence and retains the project copy. Moving a
chat preserves its transcript, including earlier replies. Reviewed publications
keep their original owner and earlier project history stays excluded from
automatic realm formation after removal. A fresh chat starts with an empty
transcript. Forking keeps the parent’s project, including when you select a
prefix. A prefix fork can recall eligible later parent turns through the project.

To import an entire local ChatGPT export, run
`motoko import-chatgpt ARCHIVE.zip --all`. ChatGPT project IDs become stable
Motoko project IDs. Where the export supplies only an ID, that ID is the
initial display name. Rerunning the import preserves names, deliberate moves
and removals. A prior exact import can acquire its exported membership. A
different version of a previously imported chat gets a separately identifiable
conversation. The active branch becomes ordinary chat history, including
supported images. Each conversation also retains the original serialized
graph with the other branches and unsupported content. Keep the ZIP to retain
the original binaries for all modalities. The importer checkpoints large chats
and prints aggregate progress, including on a resumed run.

The canonical history snapshot stores membership. The realm-local
`.chat-projects.sqlite` stores names, guidance, shared sources and retired
owners. Back up this registry and the scoped memory files with the underlying
conversation histories and owned assets. The derived `.chat-directory.sqlite`
can be rebuilt by the light maintenance lane. Existing chats start unassigned
and their reviewed realm memories retain their scope. Importing and creating
projects require no model calls.

See the [roadmap](deferred-projects.md) for planned project navigation features.

## Shared personal memory

Current builds start with automatic sharing off, including on a fresh install.
You can keep that behavior indefinitely. To try it, first mark any project
that should stay private as isolated. Run `/memory sharing enable` once for
the realm. Eligible older conversations, reviewed project memories, ordinary new
projects and unassigned chats can then contribute automatically. A chat removed
from a project stays excluded from automatic sharing while unassigned.
Membership, guidance, saved memory ownership and review status stay intact.

| Command | Effect |
| --- | --- |
| `/memory sharing status` | Show effective policy, coverage and limits for the current chat. |
| `/memory sharing enable` or `disable` | Start or stop automatic outside recall and background formation across the realm. |
| `/project create --isolated NAME` | Create a project that keeps learned context local from the start. |
| `/project memory isolated` or `shared` | Isolate the open project or return it to the realm setting. Check with `/project show`. |
| `/recall outside off` or `auto` | Stop or resume outside retrieval in this chat. The chat can still contribute elsewhere. |
| `/memory background` | Inspect up to 12 derived reports with dates, sources, applicability and possible corrections. |
| `/memory background dismiss ITEM_ID` | Suppress that unchanged report across rebuilds and exact copies. Original history is still searchable. |
| `/recall preview QUERY`, `/recall status`, `/sources` | Check model-free selection, search coverage, evidence used and omissions. |

The CLI also supports `motoko memory sharing [status|enable|disable]` and
`motoko memory background [dismiss ITEM_ID]` at realm scope. The native
session advertises `shared-memory-v1`. Preview uses lexical search. Actual
answers may follow additional leads through read-only tools.

While a participating chat is idle, light maintenance gradually indexes
eligible user text and saved project records. A visible heavy job uses the
approved local model to classify useful reports. A new conversation can use
a small dated excerpt even when your question shares no words with it.
Backfill takes time. Incomplete coverage means an update might still be missing.
No job approves a memory, publishes it to the realm or interrupts you for a
decision. F5 remains the separate queue for proposed lasting memories.

Isolation blocks contributions, incoming outside history, shared reports,
realm memories, profiles and learned procedures. It applies to exact chat IDs
and saved groups too. Own history, siblings, the selected persona and authorized
documents remain available. Automatic sharing never attaches another project's
instructions, files or images. Disabling sharing retains isolation and restores
ordinary explicit-source behavior for non-isolated chats.

Mode changes take effect before cleanup. They cannot erase previously seen
replies, copied text, imports or independent reviewed realm publications.
Use `motoko memory review` and `motoko memory forget ID` for the latter.
New replies carry source checks for automatic reuse. Older replies may lack
lineage. Start a fresh isolated chat when you need a clean transcript.

For rollback, use `/memory sharing disable` on the current runtime and inspect
status. Before downgrading, stop all clients and writers, including API access,
and save the current state separately. Restore a coherent snapshot for the older
runtime. Include the project registry, `.memory-policy-v2` marker, archives,
assets, source groups, scoped and realm memory, job ledgers, and API receipts.
Preserve current pending, consumed and completed request receipts. Keep API access
offline if the restored runtime cannot honor the current receipt ledger.
Reconcile uncertain requests before allowing further inference. Replaying a
request can repeat its effect.

## Images and selected imports

Selected ChatGPT export conversations can be imported with
`motoko import-chatgpt`. Native chats accept `/image PATH` followed by a message;
`/images clear` removes pending pictures. Newly attached images are eligible for
the current answer. Older images stay as text references, surrounding text and
any existing attributed descriptions. Search and ordinary history reads never
open their pixels. In the default tools planner, `history.read` with
`include_images: true` can explicitly select an observed image message for the
user's direct question about that specific picture. It must not request pixels
for routine memory recall or general evidence gaps. Only the final answer receives those pixels;
the evidence planner remains text-only. Legacy and query-only recall do not
automatically open historical pictures.

Image input is capped at one-eighth of the prompt budget, at most 8,192 estimated
tokens, and the remaining prompt space. Oversized images are withheld before
reading their bytes; reduce their resolution or number when needed. Captions
are not regenerated on every lookup. Automatic cached image descriptions are
still deferred; existing text is never relabelled as newly inspected pixels.
If the selected endpoint declares no image support, chat shows a
notice and continues from text with images marked unread; image questions need
an image-capable endpoint. Originals remain available for a later request.
See [import and image controls](work-items/chatgpt-import-images.md)
for selection, provenance, recovery and limits.

Use `/resume` to browse saved chats with the arrow keys, or type `/resume` plus
part of a title to filter the full conversation list. Multiword titles work.
The shell picker (`motoko resume`) supports `:next` and `:prev` pages; numbers
refer to the full list. `motoko list` prints every saved conversation and its ID.

In the TUI, **Page Up** opens the saved conversation history. Use Page Up/Page Down
or the up/down arrows to browse through earlier windows all the way to the first
retained raw message. **End**, **Esc**, **q** or Enter returns to chat with the
composer draft intact. Terminal-emulator scrollback has its own separate limit;
this browser reads the canonical archive directly. Unfinished streamed answers
appear in the live chat once you return, not in this saved-history view.

The browser keeps at most 32 small text segments, loading older or newer portions
on demand and rereading evicted pages. Long messages are segmented too. Browsing
does not call a model, attach evidence, alter the conversation, or expand model
context. It shows current message versions and text image placeholders, never
opens image files, and cannot recover text absent from the saved archive. Busy,
unavailable or changing history is reported without falling back to another chat.

The activity/reasoning pane starts **off** each time Motoko launches. F6 or
`/activity on` shows it; F6 or `/activity off` hides it again. Background work and
memory retrieval operate independently of pane visibility.

With activity visible, **Alt+Page Up / Alt+Page Down** pages through its retained
reasoning and progress. Paging up holds a temporary reading snapshot while work
continues; the pane marks it `↑ reading earlier`. **Alt+End** returns to the
latest live activity, as does paging down to the bottom. Hiding the pane or
changing conversations releases the snapshot. The same controls work in the
compact pane on narrow terminals and leave your draft and typing cursor alone.
Activity remains bounded and temporary; discarded reasoning is unavailable.
Alt+B and Alt+F move the draft cursor by one word with the pane open or closed.

`/fork [TITLE]` creates a separate conversation at the current endpoint and
switches to it. Without a title, the copy is named `Fork: ORIGINAL TITLE`.
The fork owns copies of the complete canonical history (including earlier
windows and revisions), images, summary, notes and imported source snapshot.
It retains chat settings and explicitly selected context/recall sources.
Neither branch receives future messages from the other automatically. Both
appear in `/resume`; deleting either leaves the other's copied history intact.
Forking at an earlier message is not yet supported.

Finish or stop active answers and clear queued prompts before forking. Unsent
images, queued work, background jobs and pending memory proposals are not
copied. The TUI runs the copy as a cancellable foreground CPU job with progress.
If you switch chats or queue a prompt while it runs, Motoko gives you the fork's
ID instead of moving that prompt to the new branch. Partial copies are hidden;
an interrupted copy can be retried from the original. A committed fork remains
discoverable if writing its JSON view is interrupted.

Fork provenance is additive metadata; existing conversations need no migration.
Derived indexes are not copied. Normal bounded light-lane maintenance builds
them from the fork's canonical archive. No model or cloud request is made.

## What the engine uses

The conversation planner can ask history and document services separate questions
within a shared budget. History search provides exact wording, lexical matches,
chronology and neighboring turns. Document HRAG retains lexical/path matching,
Org headings and dates, hierarchical evidence selection, compatible persisted
embeddings and configured reranking. Semantic history is a separate opt-in
candidate source; enabling it does not replace document HRAG.

Identity/personality, a verified stable profile, a few reviewed high-value
memories, relevant approved procedural guidance and working state provide a small
initial context. Raw reviewed memories remain searchable. Explicit files, saved
indexes, topic dossiers, memory dossiers and captured repository reports use
bounded evidence adapters. A captured report is labelled as a snapshot; retrieval
does not execute its original command. Missing, stale, unsafe or not-yet-migrated
sources are withheld with coverage diagnostics.

Raw history can come from the current conversation, explicitly selected chats
in the same realm, and eligible chats in the current project. A model cannot
authorize another chat or directory. Current
files are reread under current directory approvals. Indexed excerpts and generated
summaries retain their provenance and source dependencies. Correction, deletion
or revoked approval invalidates affected evidence and dependent working drafts.

Recall context follows the selected chat model's catalog context size. A
262,144-token route allows 49,152 estimated tokens of checked evidence, 24,576 of
recent planner context, 6,144 of working notes within the evidence allowance,
and 2,048 output tokens per planning call, including hidden reasoning. Its
60-minute recall deadline covers at most twelve retrieval rounds, thirteen model
calls and 36 lookups, with 1,114,464 cumulative input tokens, 26,624 output tokens,
589,824 result tokens, 540 results, 96 MiB of source reads and twelve million SQL
VM steps. Smaller models get smaller payloads and per-request context checks;
larger models scale through a 1M-token policy ceiling. These are ceilings, not
padding targets. Sufficient evidence, duplicate actions, cancellation or exhausted
budgets stop work early. Source scopes, canonical revalidation and the text-only
memory boundary still apply. `/recall status` includes content-free limits and actual
usage. A recall deadline withholds its evidence and reports incomplete recall;
final configuration/source checks use a separate short CPU budget so an expired
retrieval deadline cannot abort an otherwise valid base-context answer.

Before an answer starts and before it is saved, source checks cover the combined
history, reviewed-note and draft references, up to 796 receipts. Shared draft
dependencies are read once per verification pass while every reference is checked.
The checks use a separate CPU budget of ten seconds, twelve million SQL steps
and 96 MiB of source reads. They make no model calls or new retrieval queries. Stale,
revoked or conflicting references still stop publication. Existing receipts need
no migration.

```text
question + recent turns + verified continuity
                    |
             bounded planner
                    |
       +------------+-------------+
       |            |             |
 selected history  document HRAG  reviewed memory / procedures
       |            |             |
       +------------+-------------+
                    |
        source checks + budgeted packing
                    |
         answer + publication checks
                    |
      temporary working-state maintenance
                    |
      durable proposals await your review
```

## Controls

| Command | Effect |
| --- | --- |
| `/recall status` | Engine, selected sources, migration/embedding progress and last recall diagnostics. |
| `/recall on` / `/recall off` | Select the general / legacy conversation engine. |
| `/recall mode auto` | Use the general engine's automatic planning mode. |
| `/recall mode planner` / `/recall mode tools` | Select structured planning / bounded typed retrieval tools. |
| `/recall mode off` | Use one-shot retrieval; keep the general engine. |
| `/recall semantic on` / `/recall semantic off` | Enable / disable semantic history candidates and their background embedding work. Default: off after the measured default-enable gate failed. |
| `/recall preview QUESTION` | Inspect one-shot evidence without calling any model, even when semantic history is on. |
| `/recall plan` | Inspect the last structured lookup plan in this process; hidden reasoning is not saved. |
| `/recall sources ID...` | Select exact additional chat IDs; no IDs restores current-chat-only history. |
| `/recall groups list` / `show NAME` | Inspect reusable same-realm history selections. |
| `/recall groups save NAME ID...` / `use NAME` | Save / select a named history group. |
| `/recall groups clear` / `delete NAME` | Clear selection / remove a saved group. |
| `/recall read MESSAGE_ID [START END]` | Read an exact character span from the current chat. |
| `/recall neighbors MESSAGE_ID [RADIUS]` | Read neighboring turns, including across context windows. |
| `/recall fresh` | Start a fresh active context, retaining eight recent messages and working state. Raw history remains searchable. |
| `/recall index` | Advance one bounded light history-maintenance step and show progress. |
| `/notes` | Inspect reviewed notes, temporary drafts, pending memory proposals and maintenance. |
| F5 or `/memory proposals` | Review the current chat's proposals and their sources. Stage choices with ← approve or → reject. Tab skips, U undoes, Enter applies, and Esc discards staged choices. |
| `/notes add TEXT` / `edit ID TEXT` / `remove ID` | Maintain explicit working notes. |
| `/notes approve ID` / `reject ID` | Review a proposed durable memory. |
| `/notes retry` | Queue working-state maintenance for the next heavy background pass. |

Recall controls are also available as `motoko recall CONVERSATION_ID ACTION ...`.
`/sources` shows the evidence actually packed and its provenance. `/stop` and
Ctrl+C cancel ongoing planner/model I/O. `/bg-now` runs the existing visible
background catch-up mechanism, including opted-in history embedding work.

## Working state and durable memory

Working-note model calls share their maintenance budget with source preparation,
model admission and loading. The deadline scales with request size. A 262,144-token
route has up to twelve minutes for the pass, including a cold start and generation.
When the budget expires, the socket is interrupted
and the job reports `maintenance time budget expired`, retaining
`deadline-exhausted` in its existing failure metadata. This is distinct from
operator cancellation, which preserves the retry allowance. Existing drafts and
pending proposals survive either interruption; a subsequent pass can retry within
the existing attempt limit. No private error text is added to diagnostics.

Temporary drafts help preserve plans, open questions and hypotheses across a
fresh context. They are automatically maintained in visible heavy work and keep
source dependencies. They do not establish durable facts. `/remember` explicitly
saves memory, and `/notes approve ID` accepts a source-checked proposal. Pinning
or repeating an automatic proposal does not count as approval.

The terminal shows a count only while this conversation has proposals.
F5 preserves your draft. Opening the queue checks the cited user messages and
shows the project or realm destination. A proposal with unavailable evidence
or a changed destination can still be rejected. Applying rechecks the selected
proposals and all approval evidence before the first write. Each decision is
checkpointed separately. If interrupted, reopen the queue to see what remains.
Undo works until you apply. Afterward, use `/memory review` to inspect saved
memories, including any updated by duplicate handling.

Working-state maintenance runs at most one bounded model call per pass. A chat
route still holding useful GPU residency, its recent-chat grace period, or an
active competing request causes a scheduling deferral rather than a failed
attempt. `/notes` shows `reason: route-residency`, a durable `retry_at`, and a
separate deferral count. The next idle heavy pass retries once that time has
passed, including after restart. User cancellation also preserves the attempt
allowance. Request errors, invalid output, and other unsuccessful work retain
the three-attempt limit. Terminal reports retain the last failure's exception
type, HTTP status when available, and bounded error-log reference; they never
copy exception messages or model output into job metadata. Failures also record
the stage, such as `model-call`, `output-validation`, or `prior-drafts`.
Output validation records specific code-owned reasons, including
`unobserved-source`, `invalid-note-text`, and `non-user-proposal-source`, rather
than collapsing every rejected note into `ValueError`. Retries receive a fixed
correction hint for that category, without replaying rejected output.

The generation schema limits draft citations to the exact message IDs retained
in the fitted request. Durable proposals must cite at least one supplied user
message, and are disabled when no user statement fits. Code still independently
validates every result and rechecks sources before saving. Request fitting
includes the schema and retry guidance in the existing input allowance.

Working notes use the deployment-approved default chat model, independently of
a conversation's `/model` override. This shares the stronger model and its
residency policy with chat; it can compete for inference time, so notes stay in
visible, cancellable heavy work. On a 262,144-token route a pass reads at most
16 recent turns, with source excerpts bounded by the shared input allowance and
a 65,536-character per-source ceiling. It fits the complete request within a
65,536-token input ceiling and reserves up to 8,192 generation tokens, including
reasoning. It may produce eight temporary drafts of up to 2,048 characters each;
larger models permit up to 2,400. Durable proposals remain two per pass, at most
800 characters each, and require review. Smaller contexts reduce these limits;
unknown contexts use a conservative 4,096-token fallback. Prior drafts and older
excerpts are omitted first when the request is too large, and shortened excerpts
retain exact source receipts. Notes remain temporary; durable memory proposals
still require explicit review. An HTTP context overflow is a `context-overflow`
failure with its status code, rather than a transport deferral, and is not
replayed unchanged. `/notes retry` or a new completed answer queues fresh work.

Temporary drafts now use `working-drafts-v2`; readers also accept the old
`working-state-v1` draft format. Light maintenance upgrades the tag without
rewriting text or receipts, and subsequent heavy passes can create richer drafts.
The optional `retry_at`, `deferrals`, and `last_failure` fields extend
`working-state-v1` jobs without changing proposals or source receipts. Old
jobs without these fields remain readable and acquire them through normal
transactional maintenance; no corpus migration or source reprocessing is needed.
An already-failed old job whose only reason is `SystemExit` or `ValueError` is ambiguous: its
original scheduling or request error was discarded. Motoko does not guess or
silently restart genuine failures. After installing the fix, use `/notes retry`
to queue that job again, or complete another answer to supersede it.

For typed, source-linked reviewed notes, `/recall note JSON`,
`/recall update-note JSON` and `/recall remove-note ID` remain available. For
example:

```text
/recall note {"kind":"open_question","text":"Which earlier commitment still applies?"}
```

Unsourced notes stay unverified. Use actual receipts from `/recall read` or
`/recall preview` in the `sources` list when the note depends on earlier wording.
Offsets count Unicode characters. The types distinguish statements,
correspondence, observations, interpretations, hypotheses, preferences, decisions,
plans and questions. Evidence establishes what was said, not unspoken intent.

## Migration, bounds and recovery

Motoko upgrades old chat metadata transactionally on resume and shows a one-time
notice. Existing messages, attachments and selections survive. Larger canonical
history conversions, search backfills and evidence projections advance through
bounded light CPU maintenance. Large pasted messages are decoded into verified
passages, preserving exact offsets and complete source hashes. Incomplete coverage
is visible; a miss during migration is not proof that the source contains nothing.
No manual export/import of private chats is required.

Old document indexes that share stored chunks also recover gradually in the
light lane. Recovery matches the full content hash and creates an independently
owned copy for the selected index. It does not add the donor index's other text
to the conversation. Indexes lacking historical containment provenance still
require source reprocessing; finding matching bytes does not grant approval.

When the model's prompt budget fills, a fresh active window retains eight recent
messages, continuity and new evidence. `/compact` uses this lossless rollover for
general chats. The planner shares cumulative call, query, byte, SQL, deadline and
result budgets with evidence preparation. Exhaustion is reported rather than
silently called sufficient.

Semantic history embeds bounded raw spans through the approved embedding route.
Each completed batch and cursor commit together. Interrupted model work retries
only the uncommitted batch. Model, input-schema or dimension changes invalidate
old compatibility bindings and trigger a gradual rebuild; light maintenance
reclaims obsolete vector rows in bounded pages. Unsupported future schemas are
reported and never silently rewritten. Lexical recall remains available.

Small embedding stores are scored exactly. Larger stores use bounded approximate
bucket candidates and disclose incomplete coverage. Raw source spans are checked
again before evidence is used. History vectors and passage/search projections
live inside the owned archive and are removed when the conversation is deleted.
Model-free previews use lexical retrieval. Semantic recall is opt-in. The
default-enable criteria require paraphrase gains without chronology regressions.

Source checks continue through answer publication. Valid text interrupted by
`/stop` survives as an interrupted assistant turn; text whose authority changed
is withheld, and deleted conversations are not recreated. A restart discards only
transient plan inspection, retaining canonical history and durable checkpoints.
