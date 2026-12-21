{
  description = "Activity Companion: terms, timer and ratings for the party game Activity";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      inherit (pkgs) lib;
      python = pkgs.python3;
      project = (lib.importTOML ./pyproject.toml).project;

      # Runtime dependencies of the app; keep in sync with `dependencies` in pyproject.toml
      # (the build's runtime-deps check fails if one is missing here).
      appDeps =
        ps: with ps; [
          fastapi
          jinja2
          uvicorn
        ];
      # Offline pipeline (scanner, later OCR and ML); never part of the app image.
      pipelineDeps =
        ps:
        appDeps ps
        ++ (with ps; [
          numpy
          opencv4
          # Its own test suite expects more languages (fra, osd) than we ship.
          ((pytesseract.override { inherit tesseract; }).overridePythonAttrs { doCheck = false; })
          python-multipart
          scikit-learn
          sentence-transformers
          wordfreq
        ]);
      # Only the languages we need (the default ships all of them, ~1 GiB); tesseract needs eng.
      tesseract = pkgs.tesseract.override {
        enableLanguages = [
          "deu"
          "eng"
        ];
      };
      testDeps =
        ps: with ps; [
          httpx2 # required by fastapi.testclient
          pytest
        ];

      appSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./pyproject.toml
          ./app
          ./tests/app
        ];
      };
      src = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./pyproject.toml
          ./app
          ./pipeline
          ./tests
        ];
      };
      pipelinePython = python.withPackages (ps: pipelineDeps ps ++ testDeps ps);

      # Runs a uvicorn app from the repo root (source tree, auto-reload).
      devServer =
        name: pythonEnv: module:
        lib.getExe (
          pkgs.writeShellApplication {
            inherit name;
            runtimeInputs = [ pythonEnv ];
            text = ''exec uvicorn ${module} --reload --port ${toString port} "$@"'';
          }
        );

      app = python.pkgs.buildPythonApplication {
        pname = project.name;
        inherit (project) version;
        pyproject = true;
        src = appSrc;
        build-system = [ python.pkgs.hatchling ];
        dependencies = appDeps python.pkgs;
        nativeCheckInputs = [ python.pkgs.pytestCheckHook ] ++ testDeps python.pkgs;
        # Test the installed package (incl. templates), not the source tree on pytest's pythonpath.
        preCheck = "rm -r app";
        meta.mainProgram = "activity-companion";
      };

      port = 8000;
      uid = 1000;
    in
    {
      packages.${system} = {
        default = app;
        inherit app;

        # Load with `./result | docker load` (or `podman load`).
        dockerImage = pkgs.dockerTools.streamLayeredImage {
          name = project.name;
          tag = "latest";
          contents = [ app ];
          # /data holds the SQLite database; owned by the non-root app user.
          fakeRootCommands = ''
            mkdir -p ./data
            chown ${toString uid}:${toString uid} ./data
          '';
          config = {
            Cmd = [ (lib.getExe app) ];
            User = "${toString uid}:${toString uid}";
            Env = [
              "HOST=0.0.0.0"
              "PORT=${toString port}"
            ];
            ExposedPorts."${toString port}/tcp" = { };
            Volumes."/data" = { };
            WorkingDir = "/data";
          };
        };
      };

      apps.${system} = {
        default = {
          type = "app";
          meta.description = "Run the dev server with auto-reload (from the repo root)";
          program = devServer "dev-server" (python.withPackages appDeps) "app.main:app";
        };
        scan = {
          type = "app";
          meta.description = "Run the card scanner (from the repo root); scans go to data/scans";
          program = devServer "scan" pipelinePython "pipeline.scanner.main:app";
        };
      };

      checks.${system} = {
        # pytest for tests/app runs in the package build.
        inherit app;
        pipeline = pkgs.runCommand "pipeline-tests" { nativeBuildInputs = [ pipelinePython ]; } ''
          cd ${src}
          pytest -p no:cacheprovider tests/pipeline
          touch $out
        '';
        ruff = pkgs.runCommand "ruff-check" { nativeBuildInputs = [ pkgs.ruff ]; } ''
          cd ${src}
          ruff check --no-cache .
          ruff format --check --no-cache .
          touch $out
        '';
      };

      devShells.${system} = {
        default = pkgs.mkShell {
          packages = [
            pipelinePython
            pkgs.ruff
          ];
        };

        # Local LLM on the NVIDIA GPU (WSL). CUDA is unfree, so only this shell allows it;
        # ollama-cuda comes prebuilt from cache.nixos-cuda.org (configured on the host).
        gpu = pkgs.mkShell {
          packages = [
            pipelinePython
            pkgs.ruff
            (import nixpkgs {
              inherit system;
              config.allowUnfree = true;
            }).ollama-cuda
          ];
          shellHook = ''
            # The WSL libcuda loads its helper libraries by name from here.
            export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            export OLLAMA_MODELS="$PWD/data/models/ollama"
          '';
        };
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
