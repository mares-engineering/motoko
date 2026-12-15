# How Motoko works

Motoko runs as an ordinary user process. The `motoko` executable connects the
command line and interactive session to the services in `motoko_core/`.
The Python standard library supplies the runtime, including SQLite and HTTP.
Inference runs in a separately configured local model server.

## Follow one message

1. The terminal frontend owns the editor, pending input, history browser and
   painting. The application controller routes commands and chat messages.
   In full-screen mode, the welcome portrait and activity pane are transient
   display state. Model reasoning shown in that pane stays out of the transcript.
2. The conversation runtime selects the active window and eligible sources.
   History search and document retrieval return candidates. The preparation
   step checks each source, version and permission before packing excerpts.
   The planner has bounded calls, lookups, time and input space. Use
   `/recall status` and `/sources` to investigate an answer.
3. The model I/O layer sends the prepared request to the configured endpoint.
   An ordinary installation can use one chat endpoint. A managed installation
   may assign separate models to tasks such as summarization and embeddings.
   Check `motoko model-routes` before troubleshooting the server.
4. Motoko rechecks source authority before publishing an answer. The SQLite
   history stores canonical messages, versions and window lineage. The active
   JSON view can be reconstructed from that history. Compaction starts a fresh
   window while preserving earlier messages for search and browsing.
5. After a reply, working notes and memory proposals may be prepared in the
   background. The person using Motoko reviews proposed lasting memories.
   The separate automatic cross-project sharing policy starts disabled.
   The [conversation guide](personal-conversation.md) covers scope, isolation,
   inspection and rollback.

## Sources and storage

The OS account and permissions define the outer boundary. Configuration and
state default to the user's XDG directories. Allowlisting a directory grants
Motoko a source of documents. An index, vector, cached prompt, memory or
dossier can contain excerpts and must be protected alongside the original.
Check permissions again when reading and publishing, including after a file
is changed, access is revoked or a conversation is deleted.

Cheap deterministic upgrades run in bounded CPU batches. Model-dependent work
uses visible background jobs and durable checkpoints. Make a migration safe to
interrupt and retry. A stale artifact stays withheld until it can be verified
or regenerated. Keep the primary history and the deployment's backups private.

## Interfaces

- [Configuration and commands](motoko.md) covers permission modes, documents,
  models, skills and maintenance tools.
- [Actions and skills](agentic-capability-design.md) describes the checks
  between a proposed action and a change to a project.
- [Remote mode](remote-mode.md) uses a deployment-provided transport. A native
  session runs the application on the server. The [message API](message-api.md)
  grants narrower operations on approved conversations.
- [Voice](voice.md) uses a companion for capture and playback. The deployment
  controls the devices and credentials.
- [Maintenance and testing](motoko-self-improvement-playbook.md) and the
  [roadmap](deferred-projects.md) cover how to contribute.
