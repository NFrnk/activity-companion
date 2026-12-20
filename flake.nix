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
      testDeps =
        ps: with ps; [
          httpx2 # required by fastapi.testclient
          pytest
        ];

      src = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./pyproject.toml
          ./app
          ./tests
        ];
      };

      app = python.pkgs.buildPythonApplication {
        pname = project.name;
        inherit (project) version;
        pyproject = true;
        inherit src;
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

      apps.${system}.default = {
        type = "app";
        meta.description = "Run the dev server with auto-reload (from the repo root)";
        program = lib.getExe (
          pkgs.writeShellApplication {
            name = "dev-server";
            runtimeInputs = [ (python.withPackages appDeps) ];
            text = ''exec uvicorn app.main:app --reload --port ${toString port} "$@"'';
          }
        );
      };

      checks.${system} = {
        # pytest runs in the package build.
        inherit app;
        ruff = pkgs.runCommand "ruff-check" { nativeBuildInputs = [ pkgs.ruff ]; } ''
          cd ${src}
          ruff check --no-cache .
          ruff format --check --no-cache .
          touch $out
        '';
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          (python.withPackages (ps: appDeps ps ++ testDeps ps))
          pkgs.ruff
        ];
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
