#!/bin/sh
# Bit-exact parity: fuego_viz.py's port vs dsp/Fuegoize.hpp (vendored from frogg3rs),
# for both the FMA-contracted build (clang/GCC default) and -ffp-contract=off.
set -e
cd "$(dirname "$0")"
T="${TMPDIR:-/tmp}"
clang++ -std=c++17 -O2 -I . parity_harness.cpp -o "$T/ph_fma"
clang++ -std=c++17 -O2 -ffp-contract=off -I . parity_harness.cpp -o "$T/ph_nofma"
"$T/ph_fma" > "$T/cpp_fma.txt"; "$T/ph_nofma" > "$T/cpp_nofma.txt"
python3 verify_port.py "$T/cpp_fma.txt" fma
python3 verify_port.py "$T/cpp_nofma.txt" nofma
