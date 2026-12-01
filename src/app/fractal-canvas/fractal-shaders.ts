export const VERTEX_SHADER = `
attribute vec2 aPos;
void main() {
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

/**
 * Renders either a Julia set (uMode == 0) or a morphing Mandelbrot/multibrot
 * set (uMode == 1) with smooth (continuous) iteration colouring and an
 * animated cosine palette.
 */
export const FRAGMENT_SHADER = `
precision highp float;

uniform vec2  uRes;
uniform vec2  uCenter;
uniform float uScale;
uniform float uAngle;
uniform vec2  uC;
uniform float uTime;
uniform int   uMode;
uniform int   uMaxIter;
uniform float uDegree;
uniform vec2  uZ0;
uniform vec3  uPalA;
uniform vec3  uPalB;
uniform vec3  uPalC;
uniform vec3  uPalD;

const int HARD_MAX = 1000;
const int MAX_DEGREE = 6;

vec2 cmul(vec2 a, vec2 b) {
  return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec3 palette(float t) {
  return uPalA + uPalB * cos(6.28318 * (uPalC * t + uPalD));
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;
  float ca = cos(uAngle);
  float sa = sin(uAngle);
  uv = vec2(uv.x * ca - uv.y * sa, uv.x * sa + uv.y * ca);
  vec2 p = uCenter + uv * uScale;

  vec2 z;
  vec2 c;
  if (uMode == 0) { z = p; c = uC; }
  else            { z = uZ0; c = p; }

  // Degree d = k + t: iterate (1-t)·z^k + t·z^(k+1) + c (seam-free for any d).
  int   k = int(floor(uDegree));
  float blend = uDegree - float(k);
  bool  quadratic = uMode == 0 || (k == 2 && blend < 1e-4);

  float n = 0.0;
  float trap = 1e9;
  bool escaped = false;
  for (int i = 0; i < HARD_MAX; i++) {
    if (i >= uMaxIter) break;
    if (quadratic) {
      z = cmul(z, z) + c;
    } else {
      vec2 zk = z;
      for (int j = 1; j < MAX_DEGREE; j++) {
        if (j >= k) break;
        zk = cmul(zk, z);
      }
      z = mix(zk, cmul(zk, z), blend) + c;
    }
    float d = dot(z, z);
    trap = min(trap, d);
    if (d > 256.0) { escaped = true; break; }
    n += 1.0;
  }

  vec3 col;
  if (escaped) {
    // Smooth iteration count, generalised to degree d (bailout radius 16).
    float sn = n + 1.0 - log(log2(dot(z, z)) / 8.0) / log(max(uDegree, 1.01));
    float t = sn * 0.025 + uTime * 0.06;
    col = palette(t);
    // Soften the outer region slightly for depth.
    col *= 0.35 + 0.65 * smoothstep(0.0, 1.0, sn / 40.0 + 0.2);
  } else {
    // Interior: subtle glow based on orbit trap.
    float g = clamp(sqrt(trap), 0.0, 1.0);
    col = palette(g * 0.6 + uTime * 0.04) * (0.08 + 0.25 * (1.0 - g));
  }

  // Vignette.
  vec2 q = gl_FragCoord.xy / uRes;
  col *= 0.6 + 0.4 * pow(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.2);

  gl_FragColor = vec4(col, 1.0);
}
`;

export interface Palette {
  name: string;
  a: [number, number, number];
  b: [number, number, number];
  c: [number, number, number];
  d: [number, number, number];
}

export const PALETTES: Palette[] = [
  { name: 'Aurora',  a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.00, 0.33, 0.67] },
  { name: 'Ember',   a: [0.5, 0.3, 0.2], b: [0.5, 0.4, 0.3], c: [1.0, 1.0, 0.5], d: [0.00, 0.10, 0.20] },
  { name: 'Ocean',   a: [0.2, 0.4, 0.6], b: [0.3, 0.4, 0.4], c: [1.0, 1.0, 1.0], d: [0.30, 0.20, 0.20] },
  { name: 'Neon',    a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [2.0, 1.0, 0.0], d: [0.50, 0.20, 0.25] },
  { name: 'Mono',    a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.00, 0.00, 0.00] },
  { name: 'Lagoon',  a: [0.04, 0.26, 0.28], b: [0.04, 0.14, 0.14], c: [1.0, 1.0, 1.0], d: [0.00, 0.10, 0.12] },
  // Orange at t=0, electric cyan at t=0.5.
  { name: 'Temple',  a: [0.55, 0.62, 0.70], b: [0.45, -0.12, -0.35], c: [1.0, 1.0, 1.0], d: [0.00, 0.00, 0.00] },
];

/** Default palette index per visualization. */
export const LAGOON_PALETTE = PALETTES.length - 2;
export const TEMPLE_PALETTE = PALETTES.length - 1;
