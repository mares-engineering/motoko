# Structured message API

Private approvals retain version 1's exact conversation list (including empty
list denial). An explicit version 2 approval may instead be
`{"version":2,"principal":"OWNER_SELECTED_PRINCIPAL","scope":"all"}`.
It admits existing and future conversations in the same native store, with a
bounded inventory of 10,000 identifiers and ordinary bounded response pages.
This does not change wire requests, receipts, native histories, authentication
or model/tool authority. Deployment must bind the private approval to the
authenticated principal. Unknown scopes/fields refuse. Replacing this approval
with version 1 narrows access again after deployment reloads its credential.

The standard-library `motoko message-api` service exposes existing approved
conversations through an OS-owned private Unix socket. Deployment owns peer
authentication, the immutable policy, private approval credential, service
confinement and remote transport. This adds no HTTP listener, provider gateway,
terminal automation or separate conversation corpus.

Each connection sends one newline-terminated JSON object, keeps its write half
open and receives one final JSON object. Requests are at most 64 KiB; replies
at most 256 KiB. `version` is integer `1`; `request_id` is a canonical UUID.
Unknown and duplicate keys are rejected.

| Operation | Additional fields | Result |
| --- | --- | --- |
| `chat` | Exact `conversation_id`, inert `text` up to 8,192 characters | Native final `text`, `assistant_message_id` |
| `list` | Optional `limit` 1–20 and `before` previous page's last ID | Approved existing IDs/titles/update times and `next_cursor` |
| `history` | Exact `conversation_id`; optional `limit` 1–20 and `before` native cursor | Bounded canonical text segments, including archived windows, and `next_cursor` |

History cursors contain `revision` and a three-integer `position`. A changed
archive invalidates the cursor; callers restart paging explicitly. All requests
select their conversation explicitly; there is no shared current-conversation
setting. No operation creates/deletes/renames a conversation, attaches a path,
changes a model, dispatches a slash command or executes an action/tool.

Responses contain `version`, `request_id`, `status` and `retryable`; successful
responses have `result`. Status is `ok`, `busy`, `denied`, `unavailable`,
`interrupted` or `conflict`. Fixed error codes contain no exception prose,
prompts, paths or model output. Only `busy` permits an automatic later retry.
Disconnect/deadline cancellation is supervised; an uncertain chat is never
automatically dispatched again. Oversized answers remain in native history and
can be read through bounded history pages.

Chat uses the native general conversation engine, source verification and
canonical history transaction, including existing owner-approved retrieval and
attached documents. Approving a conversation deliberately grants answers based
on its existing context; this is broader than reading only its displayed recent
turns. Explicit legacy conversations require a local owner decision before API
chat. Real model quality and remote enrollment remain deployment acceptance.

A version 1 exact-conversation grant cannot start inference with project
context, a participating unassigned chat, or an explicit outside history
selection or group. Admission returns `project_context_approval_required`
or `shared_context_approval_required` before reserving a request. Turning
outside recall off in that chat leaves the grant unchanged. Completed replay
and authorized history remain historical reads. Broad approval is a separate
owner decision. Native interactive controls use the server's realm and the
`shared-memory-v1` feature, outside this message protocol.

When restoring a backup, keep the current request ledger including pending
and consumed IDs. Keep this API offline if the ledger cannot be reconciled.
Rewinding it can repeat effects even with a matching conversation backup.

The immutable public policy contains `version`, `principal`, `peer_user`,
`socket`, `approval_file`, `inference_directory`, `request_seconds` (1–1,800)
and `max_receipts` (1–100,000). A version 1 private approval contains the matching
`principal` and up to 100 exact `conversations` IDs. Version 2 explicitly uses
`scope:"all"` as described above.
Do not publish real conversation IDs or titles in source/store policy. Missing
or empty approval refuses; approval never silently expands to every chat.
All model calls must match the immutable managed catalog's same-realm Unix
endpoints and model IDs; absent or incompatible routes have no TCP fallback.

Private `message-api/requests-v1.sqlite3` receipts live under existing Motoko
state. Schema version 1 records UUID, principal, request hash, conversation ID,
pending/completed status and native answer ID/hash. It stores no copied prompt,
answer, history or retrieval corpus. Completed replays reread the unchanged
canonical answer. A reused UUID with different content conflicts. A crash after
native commit but before receipt completion remains uncertain; it never repeats
inference automatically. Native optimistic revisions reject stale writers.

Receipts have no automatic expiry or garbage collection: deleting one could
re-enable replay. Quota exhaustion refuses new chats. Preserve receipts with
private backups and rollback. There is no reset endpoint; any manual reset needs
stopped access and a separately reviewed recovery/re-enrollment plan. Existing
conversation/history schemas are unchanged; unsupported future receipt schemas
refuse instead of being relabelled.

Native answer evidence dependencies are retained in canonical history and returned
in chat results and each history segment as `evidence_dependencies` (at most 32
receipts and 8 KiB). These native document/memory references expose provenance
metadata, never source bodies or an API to read arbitrary referenced paths.
Native grounding/source guards still run before publication.
