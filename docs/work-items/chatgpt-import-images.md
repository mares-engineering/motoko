# ChatGPT exports and native conversation images

Motoko owns her conversation format. A versioned, local importer translates
selected ChatGPT exports into the existing canonical SQLite archive. Native
conversations and imported conversations share the same image representation.
No new runtime dependencies, cloud access, or provider credentials are needed.

## Use

Inspect a ZIP before choosing an exact conversation:

```sh
motoko import-chatgpt /path/export.zip --list
motoko import-chatgpt /path/export.zip --list --match 'Synthetic expedition'
motoko import-chatgpt /path/export.zip --conversation SOURCE_ID --inspect
motoko import-chatgpt /path/export.zip --conversation SOURCE_ID
motoko resume IMPORTED_ID
```

`--list` includes exported branch tips. `--branch NODE` imports that branch as a
separate conversation. The default follows the export's `current_node` through
its parents. The importer supports `conversations.json` and numbered
`conversations-*.json` shards, including images stored as `.dat` members and the
optional original-filename map. It does not infer project membership when the
export has no project metadata. Select by conversation ID or exact title.

To use an imported chat as an explicit history source, select its ID with
`/recall sources IMPORTED_ID`. Project membership and optional shared memory
can also make imported material eligible for recall. Review
[project isolation and sharing](../personal-conversation.md#shared-personal-memory)
before importing sensitive material.

Use `/image PATH` to copy a PNG, JPEG or still WebP into a native conversation,
then submit the message describing what to inspect. `/images clear` removes
pending attachments. Finish or clear queued prompts before attaching pictures.
Both import and attachment require `file-read` permission; the operator's
explicit selection authorizes that input file, without changing directory
allowlists. Terminals display attachment labels; no terminal graphics protocol
or external image viewer is invoked.

The selected approved model endpoint must actually accept OpenAI-compatible
`image_url` content parts with inline data URLs. Its vision model/projector and
service configuration belong to the OS configuration repository. A model name
alone does not establish a working image endpoint. Newly attached images and
explicitly requested historical images send actual pixels. When the selected endpoint declares no image support, Motoko
shows an explicit notice, marks images unread in the model context and
`/sources`, and lets text-only questions continue. It retains the selected model
and original images. It never substitutes a guessed image description; questions
requiring pixels need an image-capable endpoint.

Catalog routes may declare `image_input_supported` as a boolean. For older
catalogs declaring a `llama-server` or `llama-mtp` server and its `args`, Motoko
checks for a configured `--mmproj`/`-mm` projector. Other endpoints with unknown
capabilities retain their existing image request path. An endpoint rejection of
image input gets an actionable error without persisting its arbitrary response
body. Image counts and withholding status appear in content-free call telemetry.
These are request-time changes and additive diagnostics: old conversations,
catalogs, images and diagnostic files need no rewrite or background migration.

Ordinary recall uses the canonical text projection (surrounding text and image
labels), plus any relevant earlier descriptions with their original authorship.
It never decodes or sends pixels merely because an image-bearing message was
found. Older images in the active window follow the same rule. The bounded tools
planner is instructed to request `history.read` with `include_images: true`
only for the user's direct question about a specific image, never to enrich
memory or fill a general recall gap. Code permits only image messages observed
in its recent seed or packed search results. This sets a
source-verified request receipt for final synthesis; the planner itself receives
no image bytes. Existing round/call/lookup limits still apply. Repeated source
spans deduplicate by canonical message version and image identity. If source
verification fails or evidence is dropped, its image request is dropped too.

There is no new captioning pass or image-derived store. Automatic cached image
descriptions/OCR remain deferred; such a future artifact needs versioned source
provenance and resumable heavy-lane processing. Existing descriptions are reused
as attributed text, never promoted into fresh visual evidence.

## Fidelity and recovery

- Original source IDs, authorship, available event timestamps and model labels
  are retained as provenance. Import time remains distinct from event time.
- Only visible user/assistant text and image parts on the chosen branch enter
  canonical chat history. System instructions, tool exchanges, reasoning and
  unsupported records remain inert in an unchanged, private source snapshot.
  Alternate branches remain in that snapshot and the original ZIP; they are not
  flattened together or searched as though they happened on the selected path.
- Missing or unsupported image parts have visible placeholders and counts.
  Network references are never downloaded. Ordinary image descriptions/OCR are
  not generated by import.
- Text already present in exported `audio_transcription` parts is imported in
  message order. Audio/video assets remain unsupported; no speech recognition
  runs. For conversations imported before transcription-text support, rerun the
  same explicit selection with `--repair` to reprocess the original export.
  This updates existing message versions without duplicating turns or changing
  the storage schema. Reprocessing stays operator-initiated because the source
  ZIP is external and is not enrolled for background access.
- Repeating an unchanged import is a no-op. Later exports with the same selected
  path update existing message versions and append new turns, retaining local
  continuation. A divergent path requires an explicit separate branch import.
  `--repair` rechecks an unchanged export and restores missing image files.
- Import commits pages of 32 messages, with progress and durable source-to-native
  mappings. Ctrl+C/interruption can be recovered by repeating the same selection.
  Incomplete imports are inspectable but withheld from chat, recall and derived
  indexing until the final commit. Other foreground writers cannot silently
  overwrite import progress; normal history revision checks still apply.
- Only the recent tail enters active context; earlier turns remain in canonical
  history. Existing bounded light-lane lexical/passages maintenance indexes them
  gradually. Rollover, search, source receipts and selected cross-conversation
  recall can recover the associated original images.

## Storage, migration and boundaries

`message-parts-v1` stores ordered text/image/unavailable parts. Its deterministic
text projection includes image content hashes. Existing message hashes, source
span offsets, current-version pointers and derived invalidation therefore cover
image identity as well as text. Image bytes live in a private, conversation-owned
`CONVERSATION.assets/` directory. They are never stored as base64 in transcripts,
source receipts, diagnostics or model-call metadata. Copies deduplicate within a
conversation; separate conversations own separate lifetimes.

Existing text records retain their exact schema and hashes: they already are the
text-only representation and need no destructive rewrite, backfill or model
reprocessing. New records carry explicit parts/import schema tags; unknown tags
fail visibly. Imported archives acquire a constant-size `import_status` table
transactionally with their first canonical save. Ordinary legacy archives need
no such table. All existing history/derived-store upgrades stay in their bounded
light lane. No model-based artifact migration is introduced.

ZIP members are read directly and never extracted. Duplicate members, traversal,
links, ambiguous shards and malformed parent chains are rejected. JSON member
reads are capped at 64 MiB, graphs at 100,000 nodes, and ZIP inventories at
100,000 members and 16 GiB of declared content. Oversized unsharded exports must
be split by the exporter or a separately reviewed local preparation step.

Images have a 20 MiB byte cap and 40-million-pixel dimension cap. Header checks
identify supported formats; actual decoding remains the model server's job.
Image reads enforce owned-path containment and verify hashes and dimensions.
Requests include at most eight distinct images and 40 MiB of image bytes. A
separate conservative image-token budget is the smaller of 8,192 tokens,
one-eighth of the selected route's prompt budget, and remaining prompt space
after reserving room for request metadata. Budget checks happen before image
bytes are read. Excess images are visibly withheld; a smaller/resized input is
needed when one image alone exceeds the limit. Captured file metadata is checked during assembly
and through answer publication. Deletion tombstones win over import/attachment
writes and remove the owned images, original source snapshots and history.
Clearing pending attachments retains owned bytes until conversation deletion;
it does not rewrite historical evidence or backups.

## Validation and remaining work

The `chatgpt-import` flake check uses only generated synthetic text and images.
It covers fidelity, duplicate/update/repair behavior, branches, interruptions,
projection failure, partial-source withholding, deletion, containment, source
changes, native attachment submission, wire pixels, request caps, and image
recall after a fresh context window. The existing conversation, working-note,
history, terminal and evaluation checks remain regression gates.

Live vision requires an available, correctly configured approved endpoint and
is a separate deployment check. Search currently finds pictures through their
surrounding messages and attachment labels. Resumable image descriptions/OCR,
visual embeddings, video/audio interpretation, richer branch navigation and
inline terminal image rendering remain future work. Any model-generated image
indexes must use visible resumable heavy work and retain original-image
provenance; they must not replace the original pixels.
