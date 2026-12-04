#!/bin/sh
# Reference data for tools/parity.html (generated, not committed):
#   scenes + Python renders for seeds 1..15 (13-15 pin one newer tiling each),
#   and the C++ Fuegoize dumps as binaries.
set -e
cd "$(dirname "$0")/.."
OUT=tools/parity-data; SIZE=${SIZE:-512}; T="${TMPDIR:-/tmp}"
mkdir -p "$OUT"
for s in 1 2 3 4 5 6 7 8 9 10 11 12; do
  python3 -B python/fuego_viz.py --seed $s --export-scene > "$OUT/scene$s.json"
done
# one scene per newer tiling, so each is always covered. Julia, not a random
# fractal: 6-root Newton diverges in float32 and would mask the tiling result.
python3 -B python/fuego_viz.py --seed 13 --tess rhombille --fractal julia --export-scene > "$OUT/scene13.json"
python3 -B python/fuego_viz.py --seed 14 --tess cairo --fractal julia --export-scene > "$OUT/scene14.json"
python3 -B python/fuego_viz.py --seed 15 --tess penrose --fractal julia --export-scene > "$OUT/scene15.json"
for s in $(seq 1 15); do
  python3 -B python/fuego_viz.py --size $SIZE --scene "$OUT/scene$s.json" --out "$OUT/py$s.png" > /dev/null
done
./python/verify_port.sh > /dev/null
python3 - "$T/cpp_fma.txt" "$T/cpp_nofma.txt" "$OUT" <<'PY'
import sys, numpy as np
def load(p):
    return np.array([[int(x) for x in l.split()[1:]] for l in open(p) if l[0] == "F"], dtype=np.uint32)
fma, nofma, out = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
assert (fma[:, :3] == nofma[:, :3]).all()
cases = np.stack([fma[:, 0].view(np.float32), fma[:, 1].view(np.float32), fma[:, 2].astype(np.float32)], 1)
cases.astype(np.float32).tofile(f"{out}/fuego_cases.bin")
fma[:, 3].tofile(f"{out}/fuego_expected_fma.bin")
nofma[:, 3].tofile(f"{out}/fuego_expected_nofma.bin")
print(len(cases), "fuegoize cases written")
PY
echo "size $SIZE" > "$OUT/info.txt"
# per-stage float32 dumps (row-major, size x size) for the diagnostic seeds
python3 -B - "$OUT" $SIZE <<'PY'
import sys, json, numpy as np
sys.path.insert(0, "python")
import fuego_viz as fz
out, size = sys.argv[1], int(sys.argv[2])
for s in (2, 9, 13, 14, 15):
    dbg = {}
    fz.render(size, json.load(open(f"{out}/scene{s}.json")), debug=dbg)
    for k, v in dbg.items():
        np.ascontiguousarray(np.broadcast_to(v, (size, size)), dtype=np.float32).tofile(f"{out}/dbg{s}_{k}.bin")
print("debug dumps:", sorted(dbg))
PY
