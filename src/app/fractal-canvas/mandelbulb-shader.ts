/**
 * Raymarched Mandelbulb.
 *
 * The bulb's pole lies along object-space +z. The camera sits on world +z
 * looking toward the origin, and `uRot` (world-from-object) orients the
 * object, so the identity rotation looks straight down the pole.
 */
export const MANDELBULB_SHADER = `
precision highp float;

uniform vec2  uRes;
uniform mat3  uRot;
uniform float uDist;
uniform float uPower;
uniform float uTime;
uniform vec3  uPalA;
uniform vec3  uPalB;
uniform vec3  uPalC;
uniform vec3  uPalD;

const int   ITER      = 8;
const int   MAX_STEPS = 180;
const float BOUND_R   = 1.3;

vec3 palette(float t) {
  return uPalA + uPalB * cos(6.28318 * (uPalC * t + uPalD));
}

// Distance estimate to the Mandelbulb. trap collects orbit data for colouring.
float map(vec3 p, out vec4 trap) {
  vec3 w = p;
  float m = dot(w, w);
  float dz = 1.0;
  trap = vec4(abs(w), m);

  for (int i = 0; i < ITER; i++) {
    if (m > 256.0) break;
    float r = sqrt(m);
    dz = uPower * pow(r, uPower - 1.0) * dz + 1.0;
    float th = acos(clamp(w.z / max(r, 1e-6), -1.0, 1.0)) * uPower;
    float ph = atan(w.y, w.x) * uPower;
    float rp = pow(r, uPower);
    w = p + rp * vec3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th));
    trap = min(trap, vec4(abs(w), m));
    m = dot(w, w);
  }
  return 0.25 * log(m) * sqrt(m) / dz;
}

float mapD(vec3 p) {
  vec4 t;
  return map(p, t);
}

vec3 calcNormal(vec3 p, float e) {
  vec2 k = vec2(1.0, -1.0) * 0.5773 * e;
  return normalize(
    k.xyy * mapD(p + k.xyy) +
    k.yyx * mapD(p + k.yyx) +
    k.yxy * mapD(p + k.yxy) +
    k.xxx * mapD(p + k.xxx));
}

float calcAO(vec3 p, vec3 n) {
  float occ = 0.0;
  float sca = 1.0;
  for (int i = 0; i < 5; i++) {
    float h = 0.005 + 0.04 * float(i);
    occ += (h - mapD(p + n * h)) * sca;
    sca *= 0.8;
  }
  return clamp(1.0 - 4.0 * occ, 0.0, 1.0);
}

// Ray / sphere intersection: returns (tNear, tFar) or (-1) on miss.
vec2 iSphere(vec3 ro, vec3 rd, float r) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - r * r;
  float h = b * b - c;
  if (h < 0.0) return vec2(-1.0);
  h = sqrt(h);
  return vec2(-b - h, -b + h);
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;

  // Camera in world space, then transform the ray into object space.
  // (v * M == transpose(M) * v, i.e. object-from-world.)
  vec3 ro = vec3(0.0, 0.0, uDist) * uRot;
  vec3 rd = normalize(vec3(uv, -1.5)) * uRot;
  vec3 lig = normalize(vec3(-0.5, 0.7, 0.6)) * uRot;
  vec3 up  = vec3(0.0, 1.0, 0.0) * uRot;

  vec3 col = vec3(0.0);
  float glow = 0.0;

  vec2 bound = iSphere(ro, rd, BOUND_R);
  if (bound.y > 0.0) {
    float t = max(bound.x, 0.0);
    float pixel = 1.0 / uRes.y;
    vec4 trap = vec4(0.0);
    bool hit = false;
    float steps = 0.0;
    float closest = 1e9;

    for (int i = 0; i < MAX_STEPS; i++) {
      vec3 p = ro + rd * t;
      float h = map(p, trap);
      float eps = max(0.00015, 0.6 * pixel * t);
      closest = min(closest, h / t);
      if (h < eps) { hit = true; break; }
      t += h;
      steps += 1.0;
      if (t > bound.y) break;
    }

    if (hit) {
      vec3 p = ro + rd * t;
      float eps = max(0.00015, 0.6 * pixel * t);
      vec3 n = calcNormal(p, eps * 0.5);

      // Colour from orbit traps, gently cycling over time.
      float ct = 0.55 * clamp(trap.y, 0.0, 1.0) + 0.3 * clamp(trap.z * trap.z, 0.0, 1.0)
               + 0.15 * sqrt(clamp(trap.w, 0.0, 1.0)) + uTime * 0.015;
      vec3 base = palette(ct);

      // Occlusion: sampled AO * orbit-based cavity * step-count crevice darkening.
      float ao = calcAO(p, n);
      float cavity = clamp(0.25 + 0.75 * sqrt(clamp(trap.w * 1.4, 0.0, 1.0)), 0.0, 1.0);
      float crevice = 1.0 - clamp(steps / float(MAX_STEPS), 0.0, 1.0);
      float occ = ao * cavity * mix(0.55, 1.0, crevice);

      float dif = clamp(dot(n, lig), 0.0, 1.0);
      float amb = 0.5 + 0.5 * dot(n, up);
      vec3  hal = normalize(lig - rd);
      float spe = pow(clamp(dot(n, hal), 0.0, 1.0), 32.0) * dif;
      float fre = pow(clamp(1.0 + dot(rd, n), 0.0, 1.0), 3.0);

      col  = base * (0.35 * amb + 0.08) * occ;
      col += base * 1.4 * dif * mix(occ, 1.0, 0.35);
      col += vec3(0.6, 0.9, 0.9) * 0.35 * spe * occ;
      col += base * 0.5 * fre * occ;
    } else {
      // Faint halo hugging the surface; fades to zero well inside the bounding sphere.
      glow = pow(clamp(1.0 - closest * 30.0, 0.0, 1.0), 4.0);
    }
  }

  col += palette(uTime * 0.015 + 0.2) * 0.08 * glow;

  // Tone map + gamma.
  col = col / (1.0 + col);
  col = pow(col * 1.25, vec3(0.4545));

  // Vignette.
  vec2 q = gl_FragCoord.xy / uRes;
  col *= 0.65 + 0.35 * pow(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.2);

  gl_FragColor = vec4(col, 1.0);
}
`;
