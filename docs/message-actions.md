# Actions on a selected message

Shift+Up selects the latest saved user or assistant message in the original
history viewport. Shift+Up/Down moves between messages; Down past the newest or
Escape returns to the untouched composer. Page Up/Down still scrolls history.
The selected marker is white. In Foot and 256-color terminals, the default
assistant marker is pink without changing the terminal's palette; explicit
non-default assistant colors and terminals without color retain their settings.

Press `/` while selected to open that message's action menu. Type an action,
use Up/Down or Tab, then Enter. Escape closes the menu without changing the draft.
Ordinary typing returns to the composer. Pasted text remains literal draft text.

- `/speak` asks the optional voice companion to speak a completed assistant
  message. It makes no chat/model request and cannot speak reasoning or tool
  output. F10 then pauses/resumes/replays according to companion retention.
- `/fork` previews a fork through this message and requires another Enter to
  confirm. Escape cancels. The original conversation remains available.
- `/copy` copies the complete visible text where an existing clipboard route
  is available. In tmux it requires one attached client; ambiguous destinations
  are refused. No clipboard dependency is required for ordinary Motoko use.
- `/quote` inserts a complete editable Markdown quotation at the saved draft's
  cursor. It does not submit. A changed draft refuses a delayed insertion.

Copy, quote and speech resolve current canonical identity and content digest,
including archived/chunked text. Messages larger than 64 KiB are explicitly
refused for these actions; the full history browser remains available. No action
silently truncates a message. Corrections, deletion, conversation changes and
expired selections refuse stale actions. Native job confirmations take priority.

Selected `/fork` copies canonical message evidence only through the selected
ordinal, including its admitted images, and creates independent child identities
and revision proofs. It starts a normal fresh window with eight recent prefix
messages; earlier admitted turns remain available through ordinary canonical
recall. Later turns are never copied into the child archive. Unprovable thread
summaries, notes, drafts, explicit recall attachments and context attachments
reset rather than inheriting later evidence. Approved account-wide memories,
documents and ordinary retrieval stay current; this is not a memory time machine.
The preview states these effects. Source revisions are checked again after
confirmation and saving; staged publication and cancellation preserve recovery.

Unselected global `/fork [TITLE]` keeps its existing whole-conversation behavior.
Native local and separately admitted full application sessions use the same
storage/fork services. The full application protocol advertises optional
`selected-history-v1` controls. Older clients/servers keep their original
workflows; the separate restricted message API gains no new operation or grant.
Selection state and confirmation tokens are process/session local. Existing
fork provenance optionally records `selected_endpoint`; absence retains the
old whole-fork meaning, with no canonical database migration required.
