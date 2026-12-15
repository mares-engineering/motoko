# Optional voice companion

Motoko remains a Python-standard-library-only terminal assistant. An external
operator-controlled companion may provide dictation and read completed replies.
The operating-system deployment owns its audio devices, model runtime, private
transport, account grants and approved session directory. No microphone or ML
library is added here, and ordinary text use requires no companion.

Use `motoko --voice` for the current host/account's ordinary context, or
`motoko --remote --voice` for its separately approved remote context. These
flags dispatch to the installed `motoko-voice` helper before loading local
configuration, retrieval or conversations. The companion selects microphone,
speech workers and authentication; the child starts the original application
without the voice flag. Plain `motoko` and `motoko --remote` remain text-only.
Optional `--voice-language en|es|ru` and `--voice-input NAME` select audio
preferences for that launch. Missing companion refuses without an alternative
model, context store or authority grant.

The bridge starts only when the trusted launch environment supplies an approved
`MOTOKO_VOICE_DIRECTORY`. It exchanges bounded data over a private Unix socket.
The existing input/render owner handles all requests; network activity never
calls the chat engine or dispatches commands. One audio owner receives data at a
time. This is not a general conversation/history API or an audio-control socket.

Dictation arrives as a pending insertion. **F11** inserts the text at the
cursor for review. **F7** plays or stops the original microphone recording,
including while editing the unsent draft, with a compatible local companion.
`/voice playback` also works while the dictation is pending and the composer
is empty. Press Enter to send the draft. **F12** undoes
that insertion if the draft has not changed, restoring prior text, cursor and
folded paste spans. F11 can then insert the same dictation again. If a newer
dictation is already pending, F11 inserts the newer one. Switching conversations
retains the pending insertion but refuses to insert it into another conversation.
`/voice`, `/voice insert`,
`/voice discard` and `/voice undo` provide discoverable alternatives. The function
keys preserve an existing draft without typing a command into it.

Only a completed visible assistant reply becomes speech-eligible. The native
canonical resolver rechecks current message identity before each playback,
including cache replay. A selected historical reply can be requested explicitly
with [message actions](message-actions.md); the bridge itself cannot initiate
that gesture. Hidden reasoning,
tool output and partial/interrupted answers are excluded. The canonical answer is
saved through the ordinary history path before exposure; speech failures do not
repeat a turn. This adds no personality instruction, summary call, shorter answer,
reasoning restriction, model selection or canonical database migration. A separate optional
spoken summary would require its own explicitly requested model call.

Capture and playback controls belong to the companion on the operator's physical
computer. Merely SSHing into a remote Motoko does not make remote audio local.
With the matching companion, F10 plays a completed reply, then pauses/resumes
that same temporary audio without another synthesis or model call. After playback
finishes, a matching updated companion can retain audio so F10 replays it from
the beginning. Retention limits and any bounded runtime cache belong to
deployment. Recording and conversation/reply changes discard the current working
playback; a companion may retain other session-private entries for a later
explicit historical-message gesture. Desktop lock, session end and reboot clear
runtime audio. This adds no persistent audio history.
An admitted companion can attach to one explicitly named session; deployment
instructions and hardware acceptance belong in the OS configuration repository.
TTY/Foot/tmux and the physical keyboard/microphone still need deployment acceptance.

Speech progress and the most recent speech notice appear in the existing F6
Activity view alongside reasoning. With Activity hidden, the bottom status area
shows the same current speech status and the live activity label. The reasoning
text and activity history remain in F6. Command overlays retain a speech footer
while they cover the ordinary status and Activity views. Insertion/undo/discard
update that speech status; conversation changes clear it. The bounded speech tail is frontend-local, so
remote controller refreshes cannot erase it; later reasoning progress still
becomes the live tail. It is cleared on conversation changes and never saved to
conversation history or sent back to the model.

While recording, the `Mic:` line in the footer shows up to 2.4 seconds of
input levels, with the newest level on the right. The line stays in the footer
with F6 open. Foot displays block heights and other terminals use ASCII.
`Mic: waiting for samples` indicates that the companion has no recent
recorded samples to measure. The meter measures signal level only.

Recording status says **Recording**, shows the recorded duration and labels F9
as stopping recording. Once capture stops, the status says **Preparing
transcription**, **Waiting to transcribe** or **Transcribing**. Its clock is then
explicitly labelled **total**: it includes recording, queueing and processing,
and a ticking clock no longer means the microphone is recording. With the
matching companion, F9 during processing cancels transcription; the status
shows that changed action. Wait for **Dictation ready**, then use F11 or
`/voice insert` to insert the pending draft.

Pending dictation and bridge state live only for this process. They are not
conversation records and are lost on exit/reboot; no persistent-state migration
is needed. Ordinary submitted prompts and completed replies retain normal Motoko
history and retention. The bridge cannot approve tools, submit prompts, execute
a shell or start recording, including when transcript text begins with a slash.

Hour-length dictation uses the speech engine's full bounded transcript output
(up to 4 MiB), with a 4-MiB existing-draft bound. The local data bridge permits
64-MiB JSON frames so escaping and the original draft do not impose a smaller
transcript limit. This changes only bounded data sizes, not operations, peer
authorization, automatic submission or persistent state. A matching companion
and deployment are required. Capture length, device-loss finalization and model
processing policy remain the companion's responsibility.


Speech status is independent of command and model-selection notices. A negotiated,
process-local job snapshot stays visible in the bottom status area or pinned in
F6 Activity, including while reading earlier activity. A job from another
conversation is labelled without displaying its contents or identifiers. Status
cannot start recording, approve a tool, or submit a chat turn. Repeated pending
Speak gestures observe the same job; gesture identifiers do not revise content.
Temporary canonical-history contention withholds playback and preserves the
selection. Native services without fresh canonical validation refuse replay.
Dictation offers carry bounded session-local deduplication identifiers; repeating
an acknowledged offer never restores an already inserted or discarded draft.
