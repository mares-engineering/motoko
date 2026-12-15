{
  description = "Motoko local terminal assistant";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pkgsFor = system: import nixpkgs { inherit system; };
      src = ./.;
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
        in
        {
          default = self.packages.${system}.motoko;
          motoko = pkgs.writeShellScriptBin "motoko" ''
            export MOTOKO_REVISION="${self.rev or self.dirtyRev or "unknown"}"
            exec ${pkgs.python312}/bin/python3 ${src}/motoko "$@"
          '';
        }
      );

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/motoko";
          meta.description = "Run the Motoko local terminal assistant";
        };
      });

      checks = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
        in
        {
          remote-messages = pkgs.runCommand "motoko-remote-message-ui-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            python3 -B ${src}/tests/remote_messages_test.py
            touch "$out"
          '';
          native-application = pkgs.runCommand "motoko-native-application-tests" {
            nativeBuildInputs = [ pkgs.python312 pkgs.git ];
          } ''
            python3 -B ${src}/tests/native_application_test.py
            python3 -B ${src}/tests/application_session_test.py
            python3 -B ${src}/tests/interactive_io_test.py
            touch "$out"
          '';
          message-api = pkgs.runCommand "motoko-message-api-tests" {
            nativeBuildInputs = [ pkgs.python312 pkgs.git ];
          } ''
            export PYTHONDONTWRITEBYTECODE=1
            python3 ${src}/tests/message_api_test.py
            touch "$out"
          '';
          syntax = pkgs.runCommand "motoko-syntax-check" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
            mkdir -p "$PYTHONPYCACHEPREFIX"
            python3 -m py_compile ${src}/motoko
            touch "$out"
          '';
          model-policy = pkgs.runCommand "motoko-model-policy-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            python3 -I -B ${src}/tests/model_policy_test.py
            python3 -I -B ${src}/tests/expert_profiles_test.py
            touch "$out"
          '';
          personal-runtime = pkgs.runCommand "motoko-personal-runtime-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
            python3 ${src}/tests/personal_history_test.py
            python3 ${src}/tests/history_browser_test.py
            python3 ${src}/tests/personal_context_test.py
            python3 ${src}/tests/personal_runtime_test.py
            python3 ${src}/tests/personal_authority_test.py
            python3 ${src}/tests/source_watch_test.py
            touch "$out"
          '';
          conversation-evidence = pkgs.runCommand "motoko-conversation-evidence-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            export PYTHONDONTWRITEBYTECODE=1
            python3 ${src}/tests/conversation_upgrade_test.py
            python3 ${src}/tests/evidence_services_test.py
            python3 ${src}/tests/json_projection_test.py
            python3 ${src}/tests/artifact_read_model_test.py
            python3 ${src}/tests/working_state_test.py
            python3 ${src}/tests/conversation_evidence_test.py
            python3 ${src}/tests/test_project_history_discovery.py
            python3 ${src}/tests/test_shared_memory.py
            python3 ${src}/tests/vector_evidence_test.py
            python3 ${src}/tests/preparation_reads_test.py
            python3 ${src}/tests/conversation_revisions_test.py
            python3 ${src}/tests/skill_read_model_test.py
            python3 ${src}/tests/history_passages_test.py
            python3 ${src}/tests/history_vectors_test.py
            python3 ${src}/tests/chunk_bindings_test.py
            touch $out
          '';
          episodic-history = pkgs.runCommand "motoko-episodic-history-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
            python3 ${src}/tests/episodic_history_test.py
            python3 ${src}/tests/message_actions_test.py
            touch "$out"
          '';
          chatgpt-import = pkgs.runCommand "motoko-chatgpt-import-tests" { nativeBuildInputs = [ pkgs.python312 ]; } ''
            export PYTHONDONTWRITEBYTECODE=1
            python3 ${src}/tests/chatgpt_import_test.py
            touch "$out"
          '';
          regression =
            pkgs.runCommand "motoko-regression-tests" {
              nativeBuildInputs = [
                pkgs.python312
                pkgs.git
              ];
            }
              ''
                export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
                mkdir -p "$PYTHONPYCACHEPREFIX"
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/motoko_regression.py
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/goal_execution_test.py
                python3 ${src}/tests/state_durability_test.py
                touch "$out"
              '';
          evaluation =
            pkgs.runCommand "motoko-evaluation-harness" { nativeBuildInputs = [ pkgs.python312 ]; }
              ''
                export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
                mkdir -p "$PYTHONPYCACHEPREFIX"
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/motoko_eval.py
                touch "$out"
              '';
          memory-evaluation =
            pkgs.runCommand "motoko-longitudinal-memory-evaluation" { nativeBuildInputs = [ pkgs.python312 ]; }
              ''
                export PYTHONDONTWRITEBYTECODE=1
                python3 ${src}/tests/memory_eval_test.py
                touch "$out"
              '';
          recall-candidate =
            pkgs.runCommand "motoko-recall-candidate-evaluation" { nativeBuildInputs = [ pkgs.python312 ]; }
              ''
                export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
                mkdir -p "$out"
                python3 ${src}/tests/motoko_recall_experiment.py "$out/report.json"
              '';
          tty =
            pkgs.runCommand "motoko-tty-tests" {
              nativeBuildInputs = [
                pkgs.python312
                pkgs.tmux
              ];
            }
              ''
                export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
                mkdir -p "$PYTHONPYCACHEPREFIX"
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/motoko_tty.py
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/voice_test.py
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/activity_test.py
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/transcript_test.py
                python3 -B ${src}/tests/welcome_art_test.py
                python3 -B ${src}/tests/welcome_tty_test.py
                touch "$out"
              '';
          paste =
            pkgs.runCommand "motoko-paste-tests"
              {
                nativeBuildInputs = [
                  pkgs.python312
                  pkgs.tmux
                ];
              }
              ''
                export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
                MOTOKO_SOURCE=${src}/motoko python3 ${src}/tests/motoko_paste.py
                touch "$out"
              '';
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
        in
        {
          default = pkgs.mkShell {
            packages = [ pkgs.python312 ];
          };
        }
      );

      formatter = forAllSystems (system: (pkgsFor system).nixfmt-rfc-style);
    };
}
