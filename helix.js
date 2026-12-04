// stasis-corruption-helix -- WebGL2 port of python/fuego_viz.py render().
//
// Pass structure mirrors the Python pipeline:
//   FIELD    tessellation (tile id, edge) + fuegoized-coordinate fractal, per pixel
//   SAMPLE   the same FIELD shader on a stride grid of full-res pixels, read back
//            to build the histogram-equalisation table (Python: stable argsort rank)
//   BASE     equalised fractal value + edge = the feedback loop's dry input x
//   FEEDBACK 4 ping-pong passes of y <- (1-a) x + a Z(y), Z = 11/8 magnify, + hue echo
//   COLOR    fuego rows 2..7 + ROYGBIV hsv, quantised exactly like the Python uint8
//
// Fuegoize / FuegoStack are a GLSL port of frogg3rs app/dsp/Fuegoize.hpp; the
// integer scramble is checked against the C++ in tools/parity.html. int64 tile
// hashes are emulated with 32-bit halves so tile ids match Python exactly.

const COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform ivec2 uSize;      // full-res render size W,H (array rows run top->bottom)
uniform vec2  uCover;     // (S-W)/2, (S-H)/2 with S = max(W,H): square domain, cropped
uniform float uSm1;       // S - 1
uniform float uCrunchy;
uniform float uCrispy[6];
uniform int   uTess;      // 0 hex, 1 triangle, 2 square, 3 voronoi, 4 rhombille, 5 cairo, 6 penrose
uniform vec2  uRotCS;     // cos, sin of the tessellation rotation
uniform float uScale;
uniform float uOffset;
uniform float uPinch;     // cairo centre-segment length
uniform float uGamma[5];  // penrose pentagrid offsets (sum 0)
uniform int   uNPts;
uniform vec2  uPts[160];
uniform int   uFractal;   // 0 julia, 1 mandelbrot, 2 burning ship, 3 newton
uniform vec2  uC;         // julia c / mandelbrot centre / ship centre
uniform float uZoom;      // mandelbrot / ship zoom
uniform int   uRoots;     // newton
uniform int   uIters;

// ---- Fuegoize (app/dsp/Fuegoize.hpp) ------------------------------------
float fuegoize(float value, float knob, uint row) {
  value = max(value, 0.0);                       // C++ uint16 cast of a negative is UB
  if (knob <= 0.0) return value;
  uint bits = min(uint(floor(abs(knob * 8.0) + 0.5)), 16u);   // std::round, knob > 0
  uint mask = ((1u << bits) - 1u) & 0xFFFFu;
  float scaled = value * 255.0;
  uint inInt = uint(scaled) & 0xFFFFu;
  float rem = scaled - float(inInt);
  uint low = inInt & mask;
  low ^= (low << 3u) & mask;
  low ^= (low >> 5u) & mask;
  low ^= (low << 1u) & mask;
  uint sh = 1u + ((row % (mask + 1u)) & 0xFFu);  // cast the RESULT of the modulo to uint8
  low ^= (low >> sh) & mask;
  uint outInt = (inInt & (~mask & 0xFFFFu)) | low;
  return (float(outInt) + rem) / 255.0;
}
// FuegoStack::ApplyMusicalRow with the Crunchy-warped Crispy knob precomputed
float fz(float v, float crispyAC, uint row) {
  return fuegoize(fuegoize(v, uCrunchy, row), crispyAC, row);
}

// ---- int64 as uvec2(lo, hi) ---------------------------------------------
uvec2 neg64(uvec2 v) { uint lo = ~v.x + 1u; return uvec2(lo, ~v.y + (lo == 0u ? 1u : 0u)); }
uvec2 mulc64(int a, uint k) {                    // a * k for |a| < 2^16
  uint m = uint(abs(a));
  uint p0 = m * (k & 0xFFFFu), p1 = m * (k >> 16);
  uint lo = p0 + (p1 << 16);
  uvec2 r = uvec2(lo, (p1 >> 16) + (lo < p0 ? 1u : 0u));
  return a < 0 ? neg64(r) : r;
}
uvec2 abs64(uvec2 v) { return (v.y & 0x80000000u) != 0u ? neg64(v) : v; }
const uint HM = 1000003u;
uint mulmod(uint a, uint b) {                    // a, b < HM < 2^20
  return (((a * (b >> 10)) % HM) * 1024u + a * (b & 1023u)) % HM;
}
uint modHM(uvec2 v) { return (mulmod(v.y % HM, 954414u) + v.x % HM) % HM; }   // 2^32 mod HM
uint mod6(uvec2 v) { return ((v.y % 6u) * 4u + v.x % 6u) % 6u; }              // 2^32 mod 6

// ---- array-pixel -> domain ------------------------------------------------
vec2 uvOf(ivec2 px) { return (vec2(px) + uCover) / uSm1; }   // Python linspace(0,1,N)

// ---- tessellations: returns edge, writes tile id ------------------------------
// python _hex_round: pointy-top hex cell (circumradius 1) by cube rounding
float hexRound(float x, float y, out float qx, out float qz) {
  float cx = sqrt(3.0) / 3.0 * x - y / 3.0, cz = (2.0 / 3.0) * y, cy = -cx - cz;
  qx = roundEven(cx); float qy = roundEven(cy); qz = roundEven(cz);
  float dx = abs(qx - cx), dy = abs(qy - cy), dz = abs(qz - cz);
  bool fx = dx > dy && dx > dz, fy = !fx && dy > dz;
  if (fx) qx = -qy - qz;
  if (fy) qy = -qx - qz;
  if (!fx && !fy) qz = -qx - qy;
  return max(max(abs(qx - cx), abs(qy - cy)), abs(qz - cz));
}
// python _tile_id: coordinates shifted non-negative (TILE_ID_OFFSET) before mixing
uvec2 tileId(int a, int b, int c) {
  return mulc64(a + 4096, 73856093u) ^ mulc64(b + 4096, 19349663u) ^ mulc64(c, 83492791u);
}
float segDist(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  float t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
  return length(p - a - t * ab);
}
vec2 cairoMap(vec2 c, bool horiz, vec2 uv) { return c + (horiz ? uv : uv.yx); }

float tessellate(vec2 p, out uvec2 tid) {
  float x = p.x, y = p.y;
  if (uTess == 3) {                              // voronoi (no rotation / scale)
    float best = 1e30, second = 1e30; int bi = 0;
    for (int i = 0; i < 160; i++) {
      if (i >= uNPts) break;
      vec2 d = p - uPts[i];
      float dd = d.x * d.x + d.y * d.y;
      if (dd < best) { second = best; best = dd; bi = i; }
      else second = min(second, dd);
    }
    tid = uvec2(uint(bi), 0u);
    return clamp((sqrt(second) - sqrt(best)) * 12.0, 0.0, 1.0);
  }
  float rx = x * uRotCS.x - y * uRotCS.y, ry = x * uRotCS.y + y * uRotCS.x;
  x = rx * uScale; y = ry * uScale;
  if (uTess == 0) {                              // hex, cube rounding
    float qx, qz;
    float d = hexRound(x, y, qx, qz);
    tid = mulc64(int(qx), 73856093u) ^ mulc64(int(qz), 19349663u);
    return clamp(1.0 - d * 2.0, 0.0, 1.0);
  }
  if (uTess == 4) {                              // rhombille: hex split by 3 spokes
    float qx, qz;
    hexRound(x, y, qx, qz);
    vec2 o = vec2(x - sqrt(3.0) * (qx + qz / 2.0), y - 1.5 * qz);
    const float TAU = 6.283185307179586;
    float k = min(floor(mod(atan(o.y, o.x) - TAU / 4.0, TAU) / (TAU / 3.0)), 2.0);
    float h = sqrt(3.0) / 2.0;
    float d = h - max(max(abs(o.x), abs(0.5 * o.x + h * o.y)), abs(-0.5 * o.x + h * o.y));
    vec2 sp[3] = vec2[3](vec2(0.0, 1.0), vec2(-h, -0.5), vec2(h, -0.5));
    for (int i = 0; i < 3; i++) {
      float t = dot(o, sp[i]);
      d = min(d, t > 0.0 ? abs(o.x * sp[i].y - o.y * sp[i].x) : length(o));
    }
    tid = tileId(int(qx), int(qz), int(k));
    return clamp(d * 2.5, 0.0, 1.0);
  }
  if (uTess == 5) {                              // cairo pentagons
    float a = (1.0 - uPinch) / 2.0;
    vec2 ij = floor(vec2(x, y));
    int ci = int(ij.x), cj = int(ij.y);
    bool horiz = ((ci + cj) & 1) == 0;
    vec2 loc = vec2(x, y) - ij;
    float cu = horiz ? loc.x : loc.y, cv = horiz ? loc.y : loc.x;
    float w = a * (1.0 - 2.0 * abs(cv - 0.5));
    int side = cu < w ? 0 : (1.0 - cu < w ? 1 : (cv >= 0.5 ? 2 : 3));   // left right top bottom
    int bx = ci + int(horiz ? side == 1 : side == 2);
    int by = cj + int(horiz ? side == 2 : side == 1);
    int vert = int(horiz ? side <= 1 : side >= 2);
    float d = 1e30;
    vec2 L = vec2(a, 0.5), R = vec2(1.0 - a, 0.5);
    for (int di = -1; di <= 1; di++) for (int dj = -1; dj <= 1; dj++) {
      vec2 c = ij + vec2(float(di), float(dj));
      bool hz = (((ci + di) + (cj + dj)) & 1) == 0;
      vec2 pp = vec2(x, y);
      d = min(d, segDist(pp, cairoMap(c, hz, L), cairoMap(c, hz, R)));
      d = min(d, segDist(pp, cairoMap(c, hz, vec2(0.0, 0.0)), cairoMap(c, hz, L)));
      d = min(d, segDist(pp, cairoMap(c, hz, vec2(0.0, 1.0)), cairoMap(c, hz, L)));
      d = min(d, segDist(pp, cairoMap(c, hz, vec2(1.0, 0.0)), cairoMap(c, hz, R)));
      d = min(d, segDist(pp, cairoMap(c, hz, vec2(1.0, 1.0)), cairoMap(c, hz, R)));
    }
    tid = tileId(bx, by, vert);
    return clamp(d * 3.5, 0.0, 1.0);
  }
  if (uTess == 6) {                              // penrose P3 via de Bruijn pentagrid
    vec2 E[5];
    vec2 G = vec2(0.0);
    for (int j = 0; j < 5; j++) {
      float ang = 6.283185307179586 * float(j) / 5.0;
      E[j] = vec2(cos(ang), sin(ang));
      G += uGamma[j] * E[j];
    }
    vec2 X = vec2(x, y), z = 0.4 * (X - G);
    int pairIx = 0;
    float bestS = -1e30;                          // float32 can leave a pixel a hair outside
    uvec2 bestTid = uvec2(0u);                    // every candidate: keep the closest one
    for (int r = 0; r < 5; r++) for (int s = r + 1; s < 5; s++) {
      vec2 er = E[r], es = E[s];
      float det = er.x * es.y - er.y * es.x;
      for (int dr = 0; dr <= 1; dr++) for (int ds = 0; ds <= 1; ds++) {
        float nr = floor(dot(z, er) + uGamma[r]) + float(dr);
        float ns = floor(dot(z, es) + uGamma[s]) + float(ds);
        float br = nr - uGamma[r], bs = ns - uGamma[s];
        vec2 ip = vec2(br * es.y - bs * er.y, er.x * bs - es.x * br) / det;
        vec2 v = (nr - 1.0) * er + (ns - 1.0) * es;
        for (int j = 0; j < 5; j++)
          if (j != r && j != s) v += floor(dot(ip, E[j]) + uGamma[j]) * E[j];
        vec2 o = X - v;
        float al = (o.x * es.y - o.y * es.x) / det, be = (er.x * o.y - er.y * o.x) / det;
        if (al >= 0.0 && al < 1.0 && be >= 0.0 && be < 1.0) {
          tid = tileId(int(nr), int(ns), pairIx);
          return clamp(min(min(al, 1.0 - al), min(be, 1.0 - be)) * abs(det) * 2.5, 0.0, 1.0);
        }
        float sIn = min(min(al, 1.0 - al), min(be, 1.0 - be));
        if (sIn > bestS) { bestS = sIn; bestTid = tileId(int(nr), int(ns), pairIx); }
      }
      pairIx++;
    }
    tid = bestTid;                               // python (float64) always finds a containing rhomb
    return 0.0;                                  // on a boundary: edge distance 0
  }
  if (uTess == 1) {                              // triangle
    float a = y * 2.0 / sqrt(3.0), b = x - a / 2.0;
    float fa = floor(a), fb = floor(b), ua = a - fa, ub = b - fb;
    bool up = (ua + ub) < 1.0;
    tid = mulc64(int(fa), 2654435761u) ^ mulc64(int(fb), 40503u) ^ uvec2(up ? 1u : 0u, 0u);
    float c = up ? 1.0 - ua - ub : ua + ub - 1.0;
    float d = up ? min(min(ua, ub), c) : min(min(1.0 - ua, 1.0 - ub), c);
    return clamp(d * 3.0, 0.0, 1.0);
  }
  float fy = floor(y);                           // square, offset rows
  x += mod(fy, 2.0) * uOffset;
  float fx = floor(x), ux = x - fx, uy = y - fy;
  float d = min(min(ux, 1.0 - ux), min(uy, 1.0 - uy));
  tid = mulc64(int(fx), 73856093u) ^ mulc64(int(fy), 83492791u);
  return clamp(d * 2.0, 0.0, 1.0);
}

// ---- fractals: smooth value >= 0; 0 = inside / not escaped --------------------
vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 cdiv(vec2 a, vec2 b) { float d = dot(b, b); return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / d; }

float fractal(vec2 z) {
  if (uFractal == 3) {                           // newton z^p - 1
    z *= 1.6;
    float count = 0.0, p = float(uRoots);
    for (int i = 0; i < 60; i++) {
      vec2 zp = z;
      for (int k = 0; k < 4; k++) { if (k >= uRoots - 2) break; zp = cmul(zp, z); }
      vec2 dz = cdiv(cmul(z, zp) - vec2(1.0, 0.0), p * zp + vec2(1e-12, 0.0));
      z -= dz;
      count += length(dz) > 1e-4 ? 1.0 : 0.0;
    }
    int which = 0; float nearest = 1e30;
    for (int k = 0; k < 6; k++) {
      if (k >= uRoots) break;
      float ang = 6.283185307179586 * float(k) / p;
      float dist = length(z - vec2(cos(ang), sin(ang)));
      if (dist < nearest) { nearest = dist; which = k; }
    }
    return (float(which) + clamp(count / 40.0, 0.0, 0.999)) / p;
  }
  vec2 c, w;
  if (uFractal == 0) { w = z * 1.5; c = uC; }
  else { w = vec2(0.0); c = uC + z * uZoom; }
  for (int i = 0; i < 1024; i++) {
    if (i >= uIters) break;
    if (uFractal == 2) w = abs(w);
    w = cmul(w, w) + c;
    float m = length(w);
    if (m > 256.0) return sqrt(max(float(i) + 1.0 - log2(log2(m)), 0.0) / float(uIters));
  }
  return 0.0;
}

// FIELD for one full-res array pixel: (edge, fractal value, tile hash, page)
vec4 field(ivec2 px) {
  vec2 uv = uvOf(px);
  uvec2 tid;
  float edge = tessellate(uv * 2.0 - 1.0, tid);
  uvec2 atid = abs64(tid);
  float page = float(mod6(atid));
  float tileHash = float(mulmod(modHM(atid), 427799u)) / 1000003.0;   // 2654435761 mod HM
  float crispyAC = fuegoize(uCrispy[int(page)], uCrunchy, 14u);
  vec2 zc = vec2(fz(uv.x, crispyAC, 0u), fz(uv.y, crispyAC, 1u)) * 2.0 - 1.0;
  return vec4(edge, fractal(zc), tileHash, page);
}
`;

const VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FS_FIELD = COMMON + `
out vec4 o;
void main() { o = field(ivec2(gl_FragCoord.xy)); }`;

const FS_SAMPLE = COMMON + `
uniform ivec2 uGrid;   // sample grid size
out vec4 o;
ivec2 samplePx(ivec2 g) {
  return ivec2(vec2(g) * vec2(uSize - 1) / vec2(max(uGrid - 1, ivec2(1))) + 0.5);
}
void main() {
  ivec2 px = samplePx(ivec2(gl_FragCoord.xy));
  o = vec4(field(px).y, float(px.y * uSize.x + px.x), 0.0, 0.0);   // value, raster index
}`;

const FS_BASE = COMMON + `
uniform sampler2D uField;
uniform sampler2D uTable;   // RG32F, row-major TABLE_W wide: sorted (value, raster index) keys
uniform int uK;
out vec4 o;
bool keyLess(vec2 a, vec2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }
vec2 tableAt(int i) { return texelFetch(uTable, ivec2(i % 4096, i / 4096), 0).xy; }
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  vec4 f = texelFetch(uField, px, 0);
  float eq = 0.0;
  if (f.y > 0.0 && uK < 2) eq = 0.502;            // < 2 escaped samples: no ranks to read, use mid-range
  else if (f.y > 0.0) {                            // Python: stable-argsort rank -> linspace(0.004, 1)
    vec2 key = vec2(f.y, float(px.y * uSize.x + px.x));
    int lo = 0, hi = uK - 1;
    vec2 first = tableAt(0), last = tableAt(hi);
    float t;
    if (!keyLess(first, key)) t = 0.0;
    else if (!keyLess(key, last)) t = 1.0;
    else {
      for (int s = 0; s < 32; s++) {               // invariant: table[lo] < key <= table[hi]
        if (hi - lo <= 1) break;
        int mid = (lo + hi) / 2;
        if (keyLess(tableAt(mid), key)) lo = mid; else hi = mid;
      }
      vec2 a = tableAt(lo), b = tableAt(hi);
      float frac = a.x == b.x ? (key.y - a.y) / max(b.y - a.y, 1.0)
                              : (key.x - a.x) / max(b.x - a.x, 1e-30);
      t = (float(lo) + clamp(frac, 0.0, 1.0)) / float(uK - 1);
    }
    eq = 0.004 + 0.996 * t;
  }
  o = vec4(f.x, eq, 0.0, 0.0);                     // dry inputs: edge, equalised fractal
}`;

const FS_FEEDBACK = COMMON + `
uniform sampler2D uBase;    // (edge x, fractal x)
uniform sampler2D uPrev;    // (yE, hE, yF, hF)
uniform vec2 uAtten;        // tess, fractal
uniform int uFirst;
out vec4 o;
const float HUE_STEP = 0.45943161845207214;       // log2(11/8): 551.3 cents / 1200
// Python undecimal_indices: rint(c + (i - c) / (11/8)), c = (n-1)/2, half-even.
// Exact in integers: that source position is A / 22 with A below. (A float
// version fails on the exact .5 ties every 11th column: GPUs divide by
// multiplying with a rounded reciprocal and land a hair off the tie.)
int zoomIdx(int i, int n) {
  int A = 11 * (n - 1) + 8 * (2 * i - (n - 1));   // >= 3(n-1) >= 0
  int q = A / 22, r = A - q * 22;
  if (2 * r > 22 || (2 * r == 22 && (q & 1) == 1)) q++;
  return clamp(q, 0, n - 1);
}
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 zp = ivec2(zoomIdx(px.x, uSize.x), zoomIdx(px.y, uSize.y));
  vec2 x = texelFetch(uBase, px, 0).xy;
  vec4 prev = uFirst == 1 ? vec4(texelFetch(uBase, zp, 0).x, 0.0, texelFetch(uBase, zp, 0).y, 0.0)
                          : texelFetch(uPrev, zp, 0);
  vec2 a = uAtten;
  float wetE = a.x * prev.x, yE = (1.0 - a.x) * x.x + wetE;
  float wetF = a.y * prev.z, yF = (1.0 - a.y) * x.y + wetF;
  float hE = yE > 0.0 ? wetE * (prev.y + HUE_STEP) / yE : 0.0;
  float hF = yF > 0.0 ? wetF * (prev.w + HUE_STEP) / yF : 0.0;
  o = vec4(yE, hE, yF, hF);
}`;

const FS_COLOR = COMMON + `
uniform sampler2D uField;
uniform sampler2D uState;
out vec4 o;
vec3 hsv2rgb(float h, float s, float v) {
  float h6 = h * 6.0, f = h6 - floor(h6);
  int i = int(floor(h6)) % 6;
  float p = v * (1.0 - s), q = v * (1.0 - f * s), t = v * (1.0 - (1.0 - f) * s);
  if (i == 0) return vec3(v, t, p);
  if (i == 1) return vec3(q, v, p);
  if (i == 2) return vec3(p, v, t);
  if (i == 3) return vec3(p, q, v);
  if (i == 4) return vec3(t, p, v);
  return vec3(v, p, q);
}
void main() {
  ivec2 px = ivec2(int(gl_FragCoord.x), uSize.y - 1 - int(gl_FragCoord.y));   // screen -> array row
  vec4 f = texelFetch(uField, px, 0);
  vec4 s = texelFetch(uState, px, 0);
  bool out_ = f.y > 0.0;
  float crispyAC = fuegoize(uCrispy[int(f.w)], uCrunchy, 14u);
  float fv = out_ ? s.z : 0.0;
  float hueEcho = s.y + (out_ ? s.w : 0.0);
  float t = fz(fv, crispyAC, 2u);
  float hueOff = fz(f.z, crispyAC, 3u) * 0.35 + hueEcho;
  float e = fz(s.x, crispyAC, 4u);
  float sat = 0.75 + 0.25 * fz(clamp(1.0 - fv * 0.5, 0.0, 1.0), crispyAC, 5u);
  float bri = fz(clamp(0.35 + 0.65 * sqrt(e), 0.0, 1.0), crispyAC, 6u);
  float warp = fz(mod(t + hueOff, 1.0), crispyAC, 7u);
  float hue = clamp(warp, 0.0, 1.0) * (275.0 / 360.0);
  float val = clamp(bri * (0.25 + 0.75 * (fv > 0.0 ? 1.0 : 0.0)), 0.0, 1.0);
  vec3 rgb = floor(clamp(hsv2rgb(hue, sat, val), 0.0, 1.0) * 255.0 + 0.5) / 255.0;   // Python uint8
  o = vec4(rgb, 1.0);
}`;

const FS_FUEGO_TEST = COMMON + `
uniform sampler2D uCases;   // (value, knob, row) per texel
out vec4 o;
void main() {
  vec4 c = texelFetch(uCases, ivec2(gl_FragCoord.xy), 0);
  o = vec4(fuegoize(c.x, c.y, uint(c.z)), 0.0, 0.0, 0.0);
}`;

const TESS = { hex: 0, triangle: 1, square: 2, voronoi: 3, rhombille: 4, cairo: 5, penrose: 6 };
const FRAC = { julia: 0, mandelbrot: 1, burning_ship: 2, newton: 3 };
// must match python MANDELBROT_SPOTS
const MANDELBROT_SPOTS = [[-0.743643887, 0.131825904, 0.004], [-0.10109636, 0.95628651, 0.004],
  [-0.16070135, 1.0375665, 0.01], [-0.7453, 0.1127, 0.0015], [0.285, 0.011, 0.01],
  [0.3245, 0.04855, 0.002], [-0.761574, -0.0847596, 0.005]];
// Equalisation sampling: a grid of G x G full-res pixels. With G == W == H every
// pixel is sampled and the rank is exact (parity); live playback uses a coarser
// grid and interpolates between sampled ranks.
const DEFAULT_GRID = 192;
const TABLE_W = 4096;

export function createHelix(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true,
                                           failIfMajorPerformanceCaveat: true });
  if (!gl) throw new Error("WebGL2 unavailable");
  if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("float render targets unavailable");

  const compile = (fs) => {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const loc = {};
    return { p, u: (name) => (name in loc ? loc[name] : (loc[name] = gl.getUniformLocation(p, name))) };
  };
  const P = {
    field: compile(FS_FIELD), sample: compile(FS_SAMPLE), base: compile(FS_BASE),
    feedback: compile(FS_FEEDBACK), color: compile(FS_COLOR), fuegoTest: compile(FS_FUEGO_TEST),
  };
  gl.bindVertexArray(gl.createVertexArray());

  const makeTarget = (w, h, internal = gl.RGBA32F, format = gl.RGBA) => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.FLOAT, null);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fb, w, h };
  };
  const freeTarget = (t) => { if (t) { gl.deleteFramebuffer(t.fb); gl.deleteTexture(t.tex); } };
  const tableTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tableTex);
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  let sampleT = null, sampleBuf = null, sampleBits = null, sortKeys = null;
  let table = null, tableRows = 0;
  let T = null;   // full-res targets, rebuilt on resize

  const draw = (prog, target, w, h) => {
    gl.useProgram(prog.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null);
    gl.viewport(0, 0, w, h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const bindTex = (prog, name, unit, tex) => {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(prog.u(name), unit);
  };

  function setSceneUniforms(prog, scene, knobs, W, H, iters) {
    const u = prog.u;
    const S = Math.max(W, H);
    gl.useProgram(prog.p);
    gl.uniform2i(u("uSize"), W, H);
    gl.uniform2f(u("uCover"), (S - W) / 2, (S - H) / 2);
    gl.uniform1f(u("uSm1"), S - 1);
    gl.uniform1f(u("uCrunchy"), knobs.crunchy);
    gl.uniform1fv(u("uCrispy[0]"), knobs.crispies);
    const tp = scene.tess_params, fp = scene.fractal_params;
    gl.uniform1i(u("uTess"), TESS[scene.tessellation]);
    gl.uniform2f(u("uRotCS"), Math.cos(tp.rot || 0), Math.sin(tp.rot || 0));
    gl.uniform1f(u("uScale"), tp.scale || 1);
    gl.uniform1f(u("uOffset"), tp.offset || 0);
    gl.uniform1f(u("uPinch"), tp.pinch || 0.5);
    gl.uniform1fv(u("uGamma[0]"), tp.gamma || [0, 0, 0, 0, 0]);
    const pts = tp.points || [];
    gl.uniform1i(u("uNPts"), pts.length);
    if (pts.length) gl.uniform2fv(u("uPts[0]"), new Float32Array(pts.flat()));
    gl.uniform1i(u("uFractal"), FRAC[scene.fractal]);
    if (scene.fractal === "julia") gl.uniform2f(u("uC"), 0.7885 * Math.cos(fp.angle), 0.7885 * Math.sin(fp.angle));
    else if (scene.fractal === "mandelbrot") {
      const [cx, cy, zoom] = MANDELBROT_SPOTS[fp.spot];
      gl.uniform2f(u("uC"), cx, cy); gl.uniform1f(u("uZoom"), zoom);
    } else if (scene.fractal === "burning_ship") { gl.uniform2f(u("uC"), -1.762, -0.028); gl.uniform1f(u("uZoom"), fp.zoom); }
    gl.uniform1i(u("uRoots"), fp.roots || 3);
    gl.uniform1i(u("uIters"), iters);
  }

  // Python: ranks of escaped pixels by stable argsort -> linspace(0.004, 1, n).
  // Sorting the sampled (value, raster index) keys gives the same order; the
  // shader interpolates each full-res pixel's rank from K quantiles of it.
  // Samples are laid out in raster order, so sorting by (value, sample slot) is
  // sorting by (value, raster index). Positive float32 bit patterns order like
  // the values, so one exact float64 key bits * 2^20 + slot sorts natively.
  const SLOT = 1 << 20;   // grids up to 1024 x 1024
  function buildTable(G) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, sampleT.fb);
    gl.readPixels(0, 0, G, G, gl.RGBA, gl.FLOAT, sampleBuf);
    let n = 0;
    for (let i = 0; i < G * G; i++) if (sampleBuf[4 * i] > 0) sortKeys[n++] = sampleBits[4 * i] * SLOT + i;
    const keys = sortKeys.subarray(0, n).sort();
    const K = n > 1 ? n : 0;
    const rows = Math.max(1, Math.ceil(K / TABLE_W));
    if (rows !== tableRows) {
      tableRows = rows;
      table = new Float32Array(TABLE_W * rows * 2);
      gl.bindTexture(gl.TEXTURE_2D, tableTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, TABLE_W, rows, 0, gl.RG, gl.FLOAT, null);
    }
    for (let e = 0; e < K; e++) {
      const i = keys[e] % SLOT;
      table[2 * e] = sampleBuf[4 * i];
      table[2 * e + 1] = sampleBuf[4 * i + 1];
    }
    gl.bindTexture(gl.TEXTURE_2D, tableTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TABLE_W, rows, gl.RG, gl.FLOAT, table);
    return K;
  }

  function renderFrame(scene, knobs, W, H, { iters = 220, grid = DEFAULT_GRID } = {}) {
    const G = Math.min(grid, W, H);
    if (!sampleT || sampleT.w !== G) {
      freeTarget(sampleT);
      sampleT = makeTarget(G, G);
      sampleBuf = new Float32Array(G * G * 4);
      sampleBits = new Uint32Array(sampleBuf.buffer);
      sortKeys = new Float64Array(G * G);
    }
    if (!T || T.W !== W || T.H !== H) {
      if (T) for (const k of ["field", "base", "a", "b"]) freeTarget(T[k]);
      T = { W, H, field: makeTarget(W, H), base: makeTarget(W, H), a: makeTarget(W, H), b: makeTarget(W, H) };
    }
    for (const prog of [P.field, P.sample, P.base, P.feedback, P.color]) setSceneUniforms(prog, scene, knobs, W, H, iters);

    draw(P.field, T.field, W, H);
    gl.useProgram(P.sample.p);
    gl.uniform2i(P.sample.u("uGrid"), G, G);
    draw(P.sample, sampleT, G, G);
    const K = buildTable(G);

    gl.useProgram(P.base.p);
    bindTex(P.base, "uField", 0, T.field.tex);
    bindTex(P.base, "uTable", 1, tableTex);
    gl.uniform1i(P.base.u("uK"), K);
    draw(P.base, T.base, W, H);

    let src = T.a, dst = T.b;
    for (let k = 0; k < 4; k++) {
      gl.useProgram(P.feedback.p);
      bindTex(P.feedback, "uBase", 0, T.base.tex);
      bindTex(P.feedback, "uPrev", 1, src.tex);
      gl.uniform2f(P.feedback.u("uAtten"), knobs.attenTess, knobs.attenFractal);
      gl.uniform1i(P.feedback.u("uFirst"), k === 0 ? 1 : 0);
      draw(P.feedback, dst, W, H);
      [src, dst] = [dst, src];
    }

    T.state = src;
    gl.useProgram(P.color.p);
    bindTex(P.color, "uField", 0, T.field.tex);
    bindTex(P.color, "uState", 1, src.tex);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    draw(P.color, null, W, H);
  }

  // GPU Fuegoize over explicit cases: Float32Array of (value, knob, row) triples
  function fuegoizeCases(cases) {
    const n = cases.length / 3, w = 512, h = Math.ceil(n / w);
    const data = new Float32Array(w * h * 4);
    for (let i = 0; i < n; i++) data.set([cases[3 * i], cases[3 * i + 1], cases[3 * i + 2], 0], 4 * i);
    const inTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, inTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    const out = makeTarget(w, h);
    gl.useProgram(P.fuegoTest.p);
    bindTex(P.fuegoTest, "uCases", 0, inTex);
    draw(P.fuegoTest, out, w, h);
    const res = new Float32Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, res);
    gl.deleteTexture(inTex);
    freeTarget(out);
    const r = new Float32Array(n);
    for (let i = 0; i < n; i++) r[i] = res[4 * i];
    return r;
  }

  // parity tooling: the last frame's intermediate textures (rows = array rows)
  function readStages() {
    const read = (t) => {
      const a = new Float32Array(T.W * T.H * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
      gl.readPixels(0, 0, T.W, T.H, gl.RGBA, gl.FLOAT, a);
      return a;
    };
    return { field: read(T.field), base: read(T.base), state: read(T.state) };
  }

  return { gl, renderFrame, fuegoizeCases, readStages };
}

// ---- scenes and knob motion (mirror python draw_scene ranges / watch_knobs) ----
export function randomScene(rand = Math.random) {
  const pick = (arr) => arr[Math.floor(rand() * arr.length)];
  const uni = (a, b) => a + (b - a) * rand();
  const fractal = pick(Object.keys(FRAC)), tessellation = pick(Object.keys(TESS));
  const tess_params = {
    hex: () => ({ rot: uni(0, Math.PI), scale: uni(6, 18) }),
    triangle: () => ({ rot: uni(0, Math.PI), scale: uni(8, 22) }),
    square: () => ({ rot: uni(0, Math.PI / 2), scale: uni(5, 20), offset: uni(0, 1) }),
    voronoi: () => ({ points: Array.from({ length: 40 + Math.floor(rand() * 120) }, () => [uni(-1.1, 1.1), uni(-1.1, 1.1)]) }),
    rhombille: () => ({ rot: uni(0, Math.PI), scale: uni(6, 18) }),
    cairo: () => ({ rot: uni(0, Math.PI / 2), scale: uni(5, 16), pinch: uni(0.4, 0.7) }),
    penrose: () => {
      const g = Array.from({ length: 5 }, () => rand()), m = g.reduce((a, b) => a + b) / 5;
      return { gamma: g.map((v) => v - m), rot: uni(0, Math.PI), scale: uni(4, 12) };
    },
  }[tessellation]();
  const fractal_params = {
    julia: () => ({ angle: uni(0, 2 * Math.PI) }),
    mandelbrot: () => ({ spot: Math.floor(rand() * MANDELBROT_SPOTS.length) }),
    burning_ship: () => ({ zoom: uni(0.03, 0.08) }),
    newton: () => ({ roots: 3 + Math.floor(rand() * 4) }),
  }[fractal]();
  return { fractal, tessellation, tess_params, fractal_params };
}

export function knobsAt(t) {          // python watch_knobs
  const tau = 2 * Math.PI;
  return {
    crunchy: 0.35 + 0.20 * Math.sin(tau * t / 23.0),
    crispies: Array.from({ length: 6 }, (_, i) => 0.42 + 0.40 * Math.sin(tau * t / (9.0 + 2.3 * i) + i)),
    attenFractal: 0.40 + 0.20 * Math.sin(tau * t / 17.0 + 1.0),
    attenTess: 0.40 + 0.20 * Math.sin(tau * t / 13.0 + 2.0),
  };
}

export function sceneKnobs(scene) {   // the scene's own drawn knob values (python render)
  return { crunchy: scene.crunchy, crispies: scene.crispy_per_page,
           attenFractal: scene.atten_fractal, attenTess: scene.atten_tess };
}
