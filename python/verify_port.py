"""Compare fuego_viz.fuegoize / apply_musical_row bit-for-bit with C++ dump."""
import sys, numpy as np
FMA = sys.argv[2] == "fma"
from fuego_viz import fuegoize, apply_musical_row
def f(u): return np.array(u, dtype=np.uint32).view(np.float32)
F, M = [], []
for line in open(sys.argv[1]):
    p = line.split()
    (F if p[0] == "F" else M).append([int(x) for x in p[1:]])
F, M = np.array(F, dtype=np.int64), np.array(M, dtype=np.int64)
py = fuegoize(f(F[:,0]), f(F[:,1]), F[:,2], fma=FMA).view(np.uint32)
bad_f = int((py != F[:,3].astype(np.uint32)).sum())
pm = apply_musical_row(f(M[:,0]), f(M[:,1]), f(M[:,2]), M[:,3], fma=FMA).view(np.uint32)
bad_m = int((pm != M[:,4].astype(np.uint32)).sum())
changed = int((f(F[:,3]) != f(F[:,0])).sum())
print(f"[fma={FMA}] Fuegoize: {len(F)} cases, {bad_f} mismatches ({changed} cases where C++ changed the value)")
print(f"ApplyMusicalRow: {len(M)} cases, {bad_m} mismatches")
sys.exit(1 if bad_f or bad_m else 0)
