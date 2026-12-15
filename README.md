# Motoko

**A local alternative to ChatGPT for conversations you’d rather keep on your own machine.**

Motoko is an open-source terminal chat app with long-term memory. It runs
with [Strata](https://github.com/Niko1221/Strata) and a local model. You can
bring your ChatGPT history with you.

## Why I built it

I wanted a place to think out loud without sending the conversation to a
cloud service. I also wanted to pick it up months later without explaining
everything again.

I wrote the part between you and the model, including how Motoko searches
old chats and decides what to send with each question. For conversations I’d
rather keep private, I trust this setup because I can run it myself, inspect
the sources behind a reply, and keep whole projects separate. The chat
client uses only the Python standard library.

## Pick up where you left off

Imagine you planned a weekend around a rental car. A month later, you reopen
the chat with `/resume`.

> We’re taking the train instead. Which parts of our plan assumed we’d have a
> car, and what should we change?

Motoko can look up the original itinerary, read the messages around a booking
decision, and check a timetable you’ve shared. Type `/sources` to see what
reached the model. Want to explore a different route without losing the first
plan? `/fork Train plan` gives you an independent copy of the conversation.

### What carries over

- **One long chat.** Even after the model’s context fills up, the original
  messages remain searchable. Press **Page Up** to read them yourself.
  Working notes track decisions and open questions. Suggested lasting memories
  wait for your review. Press **F5** to see them.
- **A project.** Keep related chats, instructions, and selected documents
  together. A new chat can look up details in other conversations in that project.
  Reviewed memories default to the project you’re in.
- **Across projects, if you choose.** Automatic sharing starts **off**.
  Create a separate space with `/project create --isolated NAME` before
  enabling sharing elsewhere. Isolated projects can use their own chats and
  approved documents. They neither contribute to nor draw from shared memory.

Try `/recall preview What did we book for Saturday?` to inspect a search
without calling a model. Use `/remember I prefer to travel by train.` to save a
preference and `/memory review` to see what’s saved. Check `/memory sharing status`
before opting in with `/memory sharing enable`.

## How well does it remember?

In a test of long chats with **6,656 fictional turns** per run, Motoko’s
keyword-based history search helped the model recover **91.7% of the required
facts** on average. We asked 15 questions six times each. In **79 of 90**
attempts the automated judge found every required fact supported by the
original messages and flagged no unsupported claims.

We also tried Motoko alongside Hermes Agent, Oh My Pi, and Letta Code. All
four recovered an older detail and a later correction in a small check across
sessions. The larger comparison was inconclusive.

These tests used earlier builds. [See the scores and limitations](docs/memory-results.md).

Work on [Recuris](https://arxiv.org/abs/2608.24876) inspired Motoko’s use
of temporary working notes. A note can point back to a decision, then Motoko
can reopen the original messages to check who said what and whether it
changed. [More on the research behind the design](docs/memory-results.md#research-behind-the-design).

## Start a chat with Strata

Install [Strata](https://github.com/Niko1221/Strata#install). Run its
[terminal launcher](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md),
choose a model that fits your machine, and select **this computer only**.

```bash
strata launch
```

Once the model is ready, open another terminal. These settings use
[Strata’s local API](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
on its default port. If you picked a different port, change `8080` below.
Set the two variables for either setup. The last line launches Motoko with
[Nix](https://nixos.org/download/) and requires flakes. Skip it if you’re using Python.

```bash
export MOTOKO_ENDPOINT=http://127.0.0.1:8080/v1/chat/completions
export MOTOKO_MODEL=strata
nix run github:mares-engineering/motoko -- chat
```

With Python 3.12 you can also run from source. Keep the two environment
variables set in the terminal where you run these commands.

```bash
git clone https://github.com/mares-engineering/motoko.git
cd motoko
python3 motoko chat
```

Type `/help` in a chat. For the shell commands below, use `python3 motoko`
from the checkout or install the `motoko` command with
`nix profile install github:mares-engineering/motoko`.

## Bring over a ChatGPT conversation

List conversations in your local ChatGPT export ZIP, then substitute an ID
from the listing for `CHAT_ID`.

```bash
motoko import-chatgpt export.zip --list
motoko import-chatgpt export.zip --conversation CHAT_ID
```

Use `--all` in place of `--conversation CHAT_ID` to import the whole archive
and preserve exported project membership. Open imported chats with `/resume`.
Importing reads the ZIP locally and requires no model call.

## Privacy and dependencies

To limit the attack surface, Motoko uses Python’s built-in SQLite and HTTP
support. There are no third-party Python packages to install, no database
server to run, and no cloud account or provider API key required for local
chat. The model server runs separately.

The configured endpoint receives your prompt and any selected history,
memories, images, or document excerpts. Use a local server you trust to keep
that exchange on your machine. Protect its logs and your backups too.

By default, chats, memories, and indexes live under `~/.local/state/motoko`.
Indexes can retain excerpts. Configuration and the document allowlist live
under `~/.config/motoko`. For conversation without document access, run
`motoko permissions set chat-only`. These controls govern what Motoko retrieves.
Your OS account and file permissions protect the stored data.

## What we’re improving

We’re testing how to bring up a relevant detail from another project without
crowding out the conversation in front of you. Within a single long chat,
we’re working on finding corrections, keeping events in order, and connecting
details spread across many messages.

## Documentation

- [Usage and configuration](docs/motoko.md)
- [Conversation history, projects, and memory controls](docs/personal-conversation.md)
- [Copy, quote, speak, or fork from a selected message](docs/message-actions.md)
- [Remote terminal sessions](docs/remote-mode.md), [message API](docs/message-api.md), and [optional voice companion](docs/voice.md)
- [Architecture and storage](docs/project-context.md) and [contributing](docs/motoko-self-improvement-playbook.md)

## Development

Build and check from the repository root.

```bash
nix build
nix flake check
```

Run the evaluation harness and terminal checks on x86_64 Linux with
`nix build --no-link .#checks.x86_64-linux.evaluation .#checks.x86_64-linux.tty`.

## License

[MIT License](LICENSE). Maintained by [Mares Engineering](https://github.com/mares-engineering).
