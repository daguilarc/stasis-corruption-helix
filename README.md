# stasis-corruption-helix

Live generative visualizer: random fractals (Julia, Mandelbrot, Burning Ship,
Newton) over random tessellations (hex, triangle, offset-square, Voronoi,
rhombille, Cairo pentagonal, Penrose P3 rhombs via de Bruijn's pentagrid), fed
back through the 11th harmonic (the undecimal ratio 11/8, ~551.3 cents) with a
hue echo per pass, then bit-scrambled by **fuegoization** (the Crunchy -> Crispy
cascade from frogg3rs) and colored across the full ROYGBIV spectrum.

**Live:** https://daguilarc.github.io/stasis-corruption-helix/
Soundtrack: [Stasis Corruption Helix](https://soundcloud.com/diegomanuel92/stasis-corruption-helix)

## Layout

| Path | What |
|---|---|
| `index.html`, `helix.js` | The page: a WebGL2 port of the Python renderer |
| `seed2.json` | The opening scene (seed 2: Newton x triangles) |
| `python/fuego_viz.py` | Reference renderer (numpy); stills, `--watch` live view, `--export-scene` |
| `python/dsp/Fuegoize.hpp` | Fuegoize / FuegoStack, vendored from frogg3rs (MIT) |
| `python/verify_port.sh` | Bit-exact check of the Python Fuegoize port against the C++ header |
| `tools/parity.html`, `tools/stages.html` | GPU vs Python checks over seeds 1-15, 13-15 pinned to rhombille / Cairo / Penrose (run `tools/make_parity_data.sh` first) |

## Run locally

```sh
python3 -m http.server 8770      # then open http://127.0.0.1:8770/
python3 python/fuego_viz.py --size 3000 --seed 2 --out seed2.png
python3 python/fuego_viz.py --watch   # numpy live view at http://127.0.0.1:8765/
```

## How faithful is the WebGL port?

- Fuegoize: the scrambled 8-bit integer matches the C++ in every tested case;
  the float remainder differs in the last bits (GPU division rounding).
- Tessellation, tile ids (int64 emulated in 32-bit halves), the 11/8 zoom index
  and the feedback loop match the Python per pixel in every scene checked. For
  Penrose, float32 can occasionally leave a pixel on a rhomb boundary outside
  every candidate; the shader then takes the closest rhomb (Python never misses).
- Fractals iterate in float32 on the GPU (float64 in numpy), so chaotic boundary
  regions differ in fine detail; fuegoization amplifies that. At 512 px with
  exact equalisation, 34-99% of pixels are identical depending on the scene and
  the images are visually the same.
- Live playback estimates the histogram equalisation from a 192 x 192 sample of
  the frame instead of ranking every pixel.
- Newton with 6 roots converges differently in float32: pixels change value
  class, rank ties reshuffle, and fuegoization turns that into different fine
  noise (near 0% identical pixels) although tiles and structure match.

## Known quirk

The hex, triangle and offset-square tile ids give a tile and its point-mirror
(-a, -b) the same id about a third of the time, so some mirrored tiles share a
colour. The newer tilings use a shifted mix without this; the older ones are
left as they are so scenes using them (including the opening seed 2) don't change.

Adding the three newer tilings changed what most `--seed N` numbers draw
(the tiling is chosen from 7 instead of 4, which shifts the rest of the draw).
Seeds 2, 11 and 12 still draw what they drew before; the site opens on the
saved `seed2.json`, so it is unaffected.
