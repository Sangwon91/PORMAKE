// Vectors are arrays of three numbers, turns are unit quaternions [x, y, z, w].

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const subtract = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
export const mix = (a, b, t) => a.map((v, i) => v + t * (b[i] - v));
export const clamp = (x, low, high) => Math.min(high, Math.max(low, x));
export const smoothstep = (low, high, x) => {
  const t = clamp((x - low) / (high - low), 0, 1);
  return t * t * (3 - 2 * t);
};

export function unit(a) {
  const length = norm(a);
  return length > 0 ? scale(a, 1 / length) : [0, 0, 1];
}

// Fractional coordinates to positions; the cell holds one vector per row.
export const toCartesian = (f, cell) => [0, 1, 2].map((k) => f[0] * cell[0][k] + f[1] * cell[1][k] + f[2] * cell[2][k]);

// The matrix that turns positions into fractional coordinates, one row each.
export function inverseCell(cell) {
  const volume = dot(cell[0], cross(cell[1], cell[2]));
  return [cross(cell[1], cell[2]), cross(cell[2], cell[0]), cross(cell[0], cell[1])].map((v) => scale(v, 1 / volume));
}
export const toFractional = (p, inverse) => inverse.map((row) => dot(row, p));

export function turnAbout(axis, angle) {
  const [x, y, z] = scale(unit(axis), Math.sin(angle / 2));
  return [x, y, z, Math.cos(angle / 2)];
}

// The turn that does q first and then p.
export function multiply([ax, ay, az, aw], [bx, by, bz, bw]) {
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function normalize(q) {
  const length = Math.hypot(...q);
  return q.map((v) => v / length);
}

export const conjugate = ([x, y, z, w]) => [-x, -y, -z, w];

export function rotate([x, y, z, w], v) {
  const t = scale(cross([x, y, z], v), 2);
  return add(add(v, scale(t, w)), cross([x, y, z], t));
}

// Between two turns, along the shorter way.
export function interpolate(p, q, t) {
  const sign = p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0 ? -1 : 1;
  return normalize(p.map((v, i) => v * (1 - t) + sign * q[i] * t));
}

// The turn whose rows are the given right-handed axes: it takes them to x, y, z.
export function fromAxes(x, y, z) {
  const trace = x[0] + y[1] + z[2];
  if (trace > 0) {
    const s = 2 * Math.sqrt(1 + trace);
    return normalize([(z[1] - y[2]) / s, (x[2] - z[0]) / s, (y[0] - x[1]) / s, s / 4]);
  }
  if (x[0] > y[1] && x[0] > z[2]) {
    const s = 2 * Math.sqrt(1 + x[0] - y[1] - z[2]);
    return normalize([s / 4, (x[1] + y[0]) / s, (x[2] + z[0]) / s, (z[1] - y[2]) / s]);
  }
  if (y[1] > z[2]) {
    const s = 2 * Math.sqrt(1 + y[1] - x[0] - z[2]);
    return normalize([(x[1] + y[0]) / s, s / 4, (y[2] + z[1]) / s, (x[2] - z[0]) / s]);
  }
  const s = 2 * Math.sqrt(1 + z[2] - x[0] - y[1]);
  return normalize([(x[2] + z[0]) / s, (y[2] + z[1]) / s, s / 4, (y[0] - x[1]) / s]);
}

// Three unit vectors at right angles, from that along which the points are spread
// the most to that of the least, and how far they are spread along each: the
// eigenvectors of their covariance, by the method of Jacobi.
export function principalAxes(points) {
  const center = scale(points.reduce(add, [0, 0, 0]), 1 / points.length);
  const m = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (
    points.reduce((sum, p) => sum + (p[i] - center[i]) * (p[j] - center[j]), 0) / points.length
  )));
  const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let round = 0; round < 12; round += 1) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(m[p][q]) < 1e-12) continue;
      const angle = 0.5 * Math.atan2(2 * m[p][q], m[q][q] - m[p][p]);
      const [c, s] = [Math.cos(angle), Math.sin(angle)];
      for (let k = 0; k < 3; k += 1) [m[k][p], m[k][q]] = [c * m[k][p] - s * m[k][q], s * m[k][p] + c * m[k][q]];
      for (let k = 0; k < 3; k += 1) [m[p][k], m[q][k]] = [c * m[p][k] - s * m[q][k], s * m[p][k] + c * m[q][k]];
      const [u, v] = [axes[p], axes[q]];
      axes[p] = subtract(scale(u, c), scale(v, s));
      axes[q] = add(scale(u, s), scale(v, c));
    }
  }
  const order = [0, 1, 2].sort((i, j) => m[j][j] - m[i][i]);
  return { axes: order.map((i) => axes[i]), spreads: order.map((i) => Math.sqrt(Math.max(0, m[i][i]))) };
}

// Two unit vectors that make a right-handed system with n (Duff et al., "Building
// an orthonormal basis, revisited", JCGT 2017).
export function basis([x, y, z]) {
  const sign = z >= 0 ? 1 : -1;
  const a = -1 / (sign + z);
  const b = x * y * a;
  return [[1 + sign * x * x * a, sign * b, -sign * x], [b, sign + y * y * a, -y]];
}

// Matrices are arrays of 16 numbers, column by column, as WebGL takes them.
export function multiplyMatrices(a, b) {
  const product = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) sum += a[4 * k + row] * b[4 * column + k];
      product[4 * column + row] = sum;
    }
  }
  return product;
}

// Takes positions to the axes (right, up, back) around an origin.
export function viewMatrix(origin, right, up, back) {
  return new Float32Array([
    right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0,
    -dot(right, origin), -dot(up, origin), -dot(back, origin), 1,
  ]);
}

// `shift` moves the picture to the right and up, in halves of its size.
export function perspective(tanX, tanY, near, far, [shiftX, shiftY] = [0, 0]) {
  return new Float32Array([
    1 / tanX, 0, 0, 0, 0, 1 / tanY, 0, 0, -shiftX, -shiftY, (near + far) / (near - far), -1, 0, 0,
    (2 * near * far) / (near - far), 0,
  ]);
}

export function orthographic(halfX, halfY, near, far) {
  return new Float32Array([
    1 / halfX, 0, 0, 0, 0, 1 / halfY, 0, 0, 0, 0, 2 / (near - far), 0, 0, 0, (near + far) / (near - far), 1,
  ]);
}

// Numbers in [0, 1) that fill the square evenly for every count (the
// generalized golden ratio of M. Roberts, "The unreasonable effectiveness of
// quasirandom sequences", 2018).
export const quasiRandom = (i) => [(0.5 + 0.7548776662466927 * i) % 1, (0.5 + 0.5698402909980532 * i) % 1];

export function hexToRgb(hex) {
  const value = parseInt(hex.slice(1), 16);
  return [value >> 16, (value >> 8) & 255, value & 255].map((v) => v / 255);
}

// From the numbers in colors such as #909090 to amounts of light, and back.
export const toLinear = (rgb) => rgb.map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
export const luminance = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
