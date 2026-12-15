# Actions, skills and permissions

The application owns the operations it can perform. Model text can suggest
a plan. An action takes effect only through a recognized handler and its
validation path. See the [command reference](motoko.md) for user controls.

## Review a change to a handler

- Identify which role can call it, the allowed inputs and the effects it can
  produce. Check permission mode, source approval, project scope and ownership
  again at use time. Bind previews and confirmations to the input versions
  the user reviewed.
- Keep user-selected files and document data separate from instructions.
  Resolve paths inside authorized roots. Include symlink changes, deleted
  inputs and stale indexes in negative tests.
- Treat a skill's instructions and its executable support files separately.
  The latter require a reviewed contract and fingerprint approval. A scan
  finding needs review. A clean scan alone grants no permission.
- Project changes use typed proposals, explicit confirmation and a bounded
  apply path. A changed target invalidates the old preview. Goal runs retain
  cumulative limits and must check current authority on resume.
- Keep cancellation responsive during I/O. Make partial completion visible
  and reconcile uncertain writes before retrying. Store bounded diagnostic
  codes and avoid persisting arbitrary endpoint responses.

## Deployment boundaries

The process inherits the OS account's access. Keep service management,
privilege changes, package installation and credentials outside the assistant.
Engineering skills are disabled for chat. Developer CLI utilities and
approved project operations have their own permission checks.

A remote connection inherits only the capabilities its server explicitly
admits. The [structured message API](message-api.md) has its own approval and
replay checks. Adding a local command does not grant remote access to it.
