{  pkgs ? import <nixpkgs> {}, ... }:

pkgs.mkShell {
  nativeBuildInputs = with pkgs; [
    gcc
    python3
  ];

  buildInputs = with pkgs; [
    (python3.withPackages (ps: with ps; [
    numpy
    argparse
    ]))
  ];
  LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
}
