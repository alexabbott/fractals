/** Minimal 3×3 rotation-matrix helpers. Matrices are row-major `number[9]`. */
export type Mat3 = number[];

export const identity = (): Mat3 => [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function multiply(a: Mat3, b: Mat3): Mat3 {
  const r = new Array<number>(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    }
  }
  return r;
}

/** Rotation by `angle` radians about the (not necessarily unit) axis (x, y, z). */
export function axisAngle(x: number, y: number, z: number, angle: number): Mat3 {
  const len = Math.hypot(x, y, z);
  if (len === 0 || angle === 0) return identity();
  x /= len; y /= len; z /= len;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return [
    t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
    t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c,
  ];
}

/** Re-orthonormalise (Gram–Schmidt on columns) to stop numerical drift. */
export function orthonormalize(m: Mat3): Mat3 {
  const col = (j: number) => [m[j], m[3 + j], m[6 + j]];
  const norm = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return v.map((x) => x / l); };
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const x = norm(col(0));
  let y = col(1);
  const d = dot(x, y);
  y = norm([y[0] - d * x[0], y[1] - d * x[1], y[2] - d * x[2]]);
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
}

/** Column-major Float32Array for gl.uniformMatrix3fv (WebGL1 requires transpose = false). */
export function toColumnMajor(m: Mat3): Float32Array {
  return new Float32Array([m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]);
}
