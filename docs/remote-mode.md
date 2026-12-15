# Remote mode in the native frontend

Deployment can admit either a full native application session or the older
restricted message API. Full native sessions use the original controller for
memory, settings, jobs, native confirmations, conversation lifecycle and
retrieval; they do not load the client host's engine or state. The optional
`selected-history-v1` feature adds the [same selected-message actions](message-actions.md)
as local mode. Their fixed typed controls grant no shell, administrator or
cross-account access. The server owns the state and checks permissions on each
operation. Paths in commands refer to files on that server.

The following compatibility behavior describes the restricted message API.
It remains separately admitted and gains no new history/fork/speech authority.

`motoko --remote` (also `motoko remote`) selects the remote connection before
loading local configuration, conversation storage or engine services. Deployment
must provide the fixed `motoko-remote` transport helper for this account. Without
it the command refuses. Ordinary `motoko` keeps the host/account's native state,
retrieval and model configuration.

Both modes use the original frontend: composer, paste folding, editing keys,
conversation selection, overlays, terminal history/scrollback, resize handling,
activity presentation and manual voice controls. The remote backend supplies
only the existing approved-conversation list/history/chat protocol. It never
inherits local file, memory-management, model-control or background-job services.
No additional operation, runtime dependency or durable client archive is added.

At startup choose a conversation by title with Up/Down and Enter. `/resume`
opens the same selector; type a title after `/resume ` to filter the current
page. `/resume next` loads the next bounded server page. An exact ID can also be
used. The server checks approval again for every operation. `/help` and `/tips`
show the controls and the connection's available commands.

Page Up or `/history` opens the native history overlay. Arrow/Page Up/Down keys
browse bounded server segments, including archived windows. A changed archive
invalidates the source and requires reopening. The remote cache retains at most
32 segments; after newer segments have been evicted, End/Esc and Page Up reload
the latest text. Complete recent single-segment user prompts seed Up/Down input
recall. Continued long turns remain readable in the browser.

The current protocol supplies completed replies, without streamed tokens,
retrieval/reasoning events or reliable model/effort metadata. The frontend labels
the connection accordingly. F6 still controls the ordinary activity display;
it cannot reveal events the server has not supplied. Unsupported local commands
show an unavailable notice and cannot run services on the client.

Ctrl+C or `/stop` cancels waiting. Accepted server work may remain uncertain and
is never automatically replayed; inspect `/history` before deciding to submit a
new message. If Enter is pressed during a request, the next draft is preserved
for explicit submission afterward. Leaving closes the deployment-owned session;
a lost session refuses rather than silently opening a new connection.

The optional voice companion uses this same frontend's draft insertion/undo and
completed-answer bridge. Capture and playback remain on the physical computer;
authentication and shared conversation/speech-session policy belong to the OS
deployment. See [voice behavior](voice.md) and the [message protocol](message-api.md).
Physical microphone, speaker, keyboard and authenticator acceptance remains a
deployment step; synthetic frontend tests do not establish it.


## Chat projects over a native session

A native server advertising `chat-projects-v1` accepts typed project controls
and folder navigation. Metadata, memory and transcripts stay in the connected
realm. New clients check the feature before sending project commands. Older
clients retain conversation selection through their original choices operation.
A message-only connection keeps its narrower approval. New inference for a
project member needs the reviewed all-store grant. An exact-target caller can
still retrieve a previously completed receipt within its existing approval.
