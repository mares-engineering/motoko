# Contributing to Motoko

Start with the [architecture guide](project-context.md) and the
[existing controls](personal-conversation.md). Check the
[roadmap](deferred-projects.md) before changing retrieval, memory or storage,
and the [action boundaries](agentic-capability-design.md) before changing
permissions.

## Reproduce the problem

Use a small invented conversation or sample document. Include the command,
expected behavior and observed result. For terminal issues, give the terminal
size, color mode and key sequence. For recall issues, identify the expected
source and the step where it disappeared. Keep real transcripts, local model
catalogs, screenshots containing user data and evaluation output private.

For isolated manual tests in a fresh shell, choose temporary state and config
directories before launching Motoko. Set your own local endpoint if the test
requires inference.

```bash
sandbox=$(mktemp -d)
export MOTOKO_STATE_HOME="$sandbox/state"
export MOTOKO_CONFIG_HOME="$sandbox/config"
nix run . -- status
```

## Verify a change

Run `nix flake check` from the repository root. The checks use synthetic data.
For quick inspection or focused tests, the Nix development shell supplies
Python 3.12.

```bash
nix develop --command python3 -m py_compile motoko
nix develop --command python3 -B tests/history_passages_test.py
```

Check older saved state, interruptions and retry behavior for changes to
durable operations. Include source revocation and stale inputs in retrieval
tests. For a terminal change, exercise the interactive entry point and the
pseudo-terminal checks. Keep dependencies in the standard library.

The [memory evaluation guide](memory-evaluation.md) covers the optional
synthetic and public-data evaluator. Report scripted, integration and
live-model results separately. Document the systems and cases you tested,
any gaps and the user-visible effect in the change description.
