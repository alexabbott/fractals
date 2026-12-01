/**
 * "Sacred geometry" kaleidoscope tunnel.
 *
 * Works in log-polar space, where scaling becomes translation: rings and
 * crystal facets repeat geometrically toward the centre, so advancing
 * `uDepth` flies endlessly into the tunnel. The angle is folded into `uFolds`
 * mirrored wedges for N-fold symmetry.
 */
export const KALEIDO_SHADER = `
precision highp float;

uniform vec2  uRes;
uniform vec2  uCenter;
uniform float uScale;
uniform float uAngle;
uniform float uTime;
uniform float uDepth;   // accumulated flight distance (log-radius units)
uniform float uFolds;   // N-fold symmetry (integer valued)
uniform float uTwist;   // spiral twist (radians per log-radius unit)
uniform vec3  uPalA;
uniform vec3  uPalB;
uniform vec3  uPalC;
uniform vec3  uPalD;

const float PI  = 3.14159265;
const float TAU = 6.28318531;
const float RING_DENSITY = 1.15;   // rings per log-radius unit

vec3 palette(float t) {
  return uPalA + uPalB * cos(TAU * (uPalC * t + uPalD));
}

mat2 rot(float a) {
  float c = cos(a), s = sin(a);
  return mat2(c, -s, s, c);
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// Crystalline shards: an iterated, rotated fold produces sharp triangular
// facets. Returns (facet lighting, edge proximity, facet id).
vec3 crystal(vec2 p) {
  float light = 0.0;
  float edge = 1e9;
  float id = 0.0;
  float s = 1.0;
  for (int i = 0; i < 3; i++) {
    vec2 cell = floor(p);
    p = fract(p) - 0.5;
    id += hash(cell + float(i) * 7.31) * s;
    // Fold across both diagonals -> four triangular facets per cell.
    float fx = step(p.x, p.y), fy = step(p.x, -p.y);
    if (p.x < p.y) p = p.yx;
    if (p.x < -p.y) p = -p.yx;
    // Each facet tilts a different way: light it like a cut gem.
    float h = hash(cell * 1.7 + fx * 3.1 + fy * 5.3 + float(i));
    light += (h * 0.8 + 0.2 * (0.5 - p.x)) * s;
    edge = min(edge, abs(p.x - abs(p.y)) * s);
    edge = min(edge, (0.5 - p.x) * s);
    p = rot(0.7 + 0.4 * float(i)) * p * 2.3;
    s *= 0.45;
  }
  return vec3(light / 1.65, edge, fract(id));
}

// Neon line glow for a signed distance d (screen units).
float neon(float d, float width) {
  d = abs(d);
  return width / (d + width * 0.5) * exp(-d * 45.0);
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;
  uv = rot(-uAngle) * uv;
  vec2 p = uCenter + uv * uScale;

  float r = max(length(p), 1e-5);
  float lr = log(r);
  float a = atan(p.y, p.x) + uTwist * lr;

  // Fold the angle into mirrored wedges: am in [-seg/2, seg/2].
  float seg = TAU / uFolds;
  float am = mod(a + seg * 0.5, seg) - seg * 0.5;
  float af = abs(am);

  // Polygon "radius": constant along the edges of a regular N-gon
  // (edges centred in each wedge), and of the N-gon rotated half a wedge (star).
  float polyR = r * cos(af) / cos(seg * 0.5);
  float starR = r * cos(seg * 0.5 - af);

  // ---- Crystal shards (log-polar: long radial blades that stream outward) ----
  float k = uFolds / TAU;
  vec2 q = vec2((lr - uDepth) * k * 1.1, af * k * 2.6);
  vec3 cr = crystal(q);
  vec3 navy   = vec3(0.02, 0.03, 0.14);
  vec3 indigo = vec3(0.16, 0.12, 0.48);
  vec3 violet = vec3(0.62, 0.36, 0.86);
  float L = cr.x;
  vec3 col = mix(navy, indigo, smoothstep(0.1, 0.55, L));
  col = mix(col, violet, smoothstep(0.55, 0.95, L));
  // Iridescent glints along facet edges.
  float facetEdge = exp(-cr.y * 120.0);
  col += palette(cr.z + lr * 0.3 + uTime * 0.03) * facetEdge * 0.3;
  // Warm inner chamber, cool outer hall.
  col *= mix(vec3(1.25, 0.75, 0.85), vec3(0.85, 0.95, 1.2), smoothstep(-2.0, 0.0, lr));
  col *= smoothstep(-4.0, -0.5, lr) * 0.75 + 0.25;

  // ---- Neon rings: polygons and stars, alternating ----
  float ringT = log(polyR) * RING_DENSITY + uDepth * RING_DENSITY;
  float ringId = floor(ringT + 0.5);
  float ringD = (ringT - ringId) / RING_DENSITY * polyR;      // ≈ screen-space distance
  float starT = log(starR) * RING_DENSITY + uDepth * RING_DENSITY + 0.5;
  float starId = floor(starT + 0.5);
  float starD = (starT - starId) / RING_DENSITY * starR;

  // Each ring gets its own colour, cycling over time and depth.
  vec3 ringCol = palette(ringId * 0.5 + uTime * 0.02);
  vec3 starCol = palette(starId * 0.5 + 0.25 + uTime * 0.02);
  // Fade rings out where they'd shrink below a pixel near the centre.
  float ringFade = smoothstep(-6.0, -3.0, lr);
  col += ringCol * neon(ringD / uScale, 0.006) * ringFade * 1.1;
  col += starCol * neon(starD / uScale, 0.004) * ringFade * 0.7 * step(0.5, mod(starId, 2.0));

  // Radial spokes along wedge boundaries (vertices of the polygons).
  float spokeD = (seg * 0.5 - af) * r / uScale;
  col += palette(0.5 + uTime * 0.02) * neon(spokeD, 0.0025) * 0.35 * smoothstep(-4.0, -1.0, lr);

  // Radiant core.
  float rs = r / uScale;
  float core = 0.045 / (rs + 0.045);
  // Thin starburst rays radiating from the core.
  float rays = pow(max(cos(af * uFolds * 2.0), 0.0), 24.0) * exp(-rs * 9.0);
  col += vec3(1.0, 0.9, 0.85) * (core * core * 1.1 + rays * 0.5);

  // Tone map, gamma, vignette.
  col = col / (1.0 + col * 0.45);
  vec2 sq = gl_FragCoord.xy / uRes;
  col *= 0.55 + 0.45 * pow(16.0 * sq.x * sq.y * (1.0 - sq.x) * (1.0 - sq.y), 0.25);

  gl_FragColor = vec4(col, 1.0);
}
`;
