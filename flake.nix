{
  description = "Activity Companion: terms, timer and ratings for the party game Activity";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3;

      # Runtime dependencies of the app; keep in sync with `dependencies` in pyproject.toml.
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
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          (python.withPackages (ps: appDeps ps ++ testDeps ps))
          pkgs.ruff
        ];
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
