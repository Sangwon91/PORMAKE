// How much light a surface of small mirrors (GGX) reflects in total, for the
// cosine of the view and the roughness: the two numbers a, b of a share
// f0 * a + b of the light, where f0 is the reflectance at normal incidence
// (Karis, "Real shading in Unreal Engine 4", 2013).

export const ALBEDO_SIZE = 32;
const SAMPLES = 256;

export function albedoTable() {
  const table = new Float32Array(2 * ALBEDO_SIZE * ALBEDO_SIZE);
  for (let row = 0; row < ALBEDO_SIZE; row += 1) {
    const alpha = Math.max(1e-4, (row / (ALBEDO_SIZE - 1)) ** 2);
    for (let column = 0; column < ALBEDO_SIZE; column += 1) {
      table.set(albedo(Math.max(0.004, column / (ALBEDO_SIZE - 1)), alpha), 2 * (row * ALBEDO_SIZE + column));
    }
  }
  return table;
}

function albedo(cosine, alpha) {
  const v = [Math.sqrt(1 - cosine * cosine), 0, cosine];
  const a2 = alpha * alpha;
  const smith = (z) => (2 * z) / (z + Math.sqrt(a2 + (1 - a2) * z * z));
  const sums = [0, 0];
  for (let i = 0; i < SAMPLES; i += 1) {
    const [x, y, z] = visibleMirror(v, alpha, (i + 0.5) / SAMPLES, reverseBits(i));
    const vh = Math.max(1e-6, v[0] * x + v[2] * z);
    const lz = 2 * vh * z - v[2];
    if (lz <= 0) continue;
    // Both directions free, relative to the view alone.
    const l = Math.sqrt(a2 + (1 - a2) * lz * lz) * cosine;
    const w = Math.sqrt(a2 + (1 - a2) * cosine * cosine) * lz;
    const share = ((2 * lz * cosine) / (l + w)) / smith(cosine);
    const grazing = (1 - vh) ** 5;
    sums[0] += (share * (1 - grazing)) / SAMPLES;
    sums[1] += (share * grazing) / SAMPLES;
  }
  return sums;
}

// A mirror as seen from v (Dupuy and Benyoub, "Sampling visible GGX normals
// with spherical caps", 2023).
function visibleMirror(v, alpha, u1, u2) {
  const length = Math.hypot(alpha * v[0], alpha * v[1], v[2]);
  const stretched = [(alpha * v[0]) / length, (alpha * v[1]) / length, v[2] / length];
  const angle = 2 * Math.PI * u1;
  const z = (1 - u2) * (1 + stretched[2]) - stretched[2];
  const s = Math.sqrt(Math.max(0, 1 - z * z));
  const h = [alpha * (s * Math.cos(angle) + stretched[0]), alpha * (s * Math.sin(angle) + stretched[1]), z + stretched[2]];
  const norm = Math.hypot(...h);
  return h.map((x) => x / norm);
}

function reverseBits(i) {
  let [bits, value, place] = [i, 0, 0.5];
  while (bits) {
    if (bits & 1) value += place;
    bits >>= 1;
    place /= 2;
  }
  return value;
}
