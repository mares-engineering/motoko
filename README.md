# Motoko

Motoko is a personal assistant for the terminal. Chat with a local llama.cpp
model, pick up a saved conversation, and ask questions about notes you choose
to share. You can review what Motoko remembers and inspect the sources it
included in an answer.

Motoko uses the Python standard library and is maintained by
[Mares Engineering](https://github.com/mares-engineering).

## First chat

Install [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
and choose a chat-capable GGUF model. Start the server in
one terminal, replacing the model path with your own.

```bash
llama-server --model /path/to/chat-model.gguf --alias motoko-local --host 127.0.0.1 --port 8080
```

Leave the server running. In another terminal, set the full chat-completions
URL and the model alias, then launch Motoko with Nix.

```bash
export MOTOKO_ENDPOINT=http://127.0.0.1:8080/v1/chat/completions
export MOTOKO_MODEL=motoko-local
nix run github:mares-engineering/motoko -- chat
```

With Python 3.12 you can also run Motoko directly from source. Keep the
two environment variables above and run the following in a terminal.

```bash
git clone https://github.com/mares-engineering/motoko.git
cd motoko
python3 motoko chat
```

Try asking for a weekend itinerary, then type `/help` to see in-chat commands.
In the shell examples below, replace `motoko` with `python3 motoko` when
running from source. For a persistent command with Nix, use
`nix profile install github:mares-engineering/motoko`.

## Conversations, memory, and sources

- Open `/resume` to find past conversations. Press **Page Up** in a chat to
  browse its saved history.
- Save a preference with `/remember I prefer to travel by train.` Press
  **F5** or enter `/memory proposals` to review suggested memories. Use
  `/memory review` to inspect saved memories.
- Create a project with `/project create Trips`. Use the ID it prints in
  `/new --project PROJECT_ID Weekend itinerary` to start a chat in that
  project. Project chats can share instructions and selected sources.
- To ask about a note, run `motoko allow-dir ~/notes` in your shell with the
  directory you want to allow. In chat, enter `/read ~/notes/itinerary.md`
  with the file you want to attach. After Motoko answers, use `/sources` to
  see what went into the answer. Try
  `/recall preview What did I plan for Saturday?` to inspect selected
  evidence without a model call.

Automatic memory sharing across an account starts off. Use
`/memory sharing status` to check the policy and
`/memory sharing enable` to opt in. Create an isolated project with
`/project create --isolated NAME` to keep its learned context within the
project.

## Import a ChatGPT export

List conversations in a local export ZIP, then use an ID from the listing
to import one.

```bash
motoko import-chatgpt export.zip --list
motoko import-chatgpt export.zip --conversation CHAT_ID
```

Use `--all` in place of `--conversation CHAT_ID` to import the whole archive
and preserve exported project membership. Open the imported chats with
`/resume`. Importing reads the ZIP locally and requires no model call.

## Where data goes

Conversations, saved memories, and derived document indexes are stored under
`~/.local/state/motoko` by default. Configuration and the document allowlist
live under `~/.config/motoko`. Document retrieval reads files from directories
you approve and can retain excerpts in local state. Model requests go to the
configured endpoint and can include selected conversation history, memory,
and document excerpts.

## Documentation

- [Usage and configuration](docs/motoko.md)
- [Conversation history, projects, and memory controls](docs/personal-conversation.md)
- [Copy, quote, speak, or fork from a selected message](docs/message-actions.md)
- [Remote terminal sessions](docs/remote-mode.md), [structured message API](docs/message-api.md), and [optional voice companion](docs/voice.md)

## Development

See the [architecture guide](docs/project-context.md) for a map of the code
and the [contribution guide](docs/motoko-self-improvement-playbook.md)
for test and review practices. Build and validate from the repository root.

```bash
nix build
nix flake check
```

To run the evaluation harness and terminal checks on x86_64 Linux, use
`nix build --no-link .#checks.x86_64-linux.evaluation .#checks.x86_64-linux.tty`.

## License

[MIT License](LICENSE).
