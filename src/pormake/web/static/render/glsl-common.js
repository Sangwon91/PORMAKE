// Parts of shaders that the rasterizer and the path tracer share. That both
// use the same shapes, materials and light is why their pictures agree.
//
// Everything is computed in the coordinates of the model, in angstrom. Only
// the light belongs to the studio, which stays where it is while the model
// turns: `uStudio` takes directions there.

export const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp sampler2DArray;
const float PI = 3.14159265359;
float square(float x) { return x * x; }
float largest(vec3 v) { return max(v.x, max(v.y, v.z)); }
float brightness(vec3 color) { return dot(color, vec3(0.2126, 0.7152, 0.0722)); }
`;

// The camera: a ray for every point of the picture.
export const CAMERA = `
uniform vec3 uEye, uRight, uUp, uBack;
uniform vec2 uTan;      // half width and height of the picture at distance 1
uniform vec2 uShift;    // of the picture, to smooth edges over several frames
uniform bool uParallel; // rays do not spread, uTan is in angstrom
void cameraRay(vec2 place, out vec3 origin, out vec3 direction) {
  vec2 at = (2.0 * place - 1.0 - uShift) * uTan;
  origin = uParallel ? uEye + uRight * at.x + uUp * at.y : uEye;
  direction = uParallel ? -uBack : normalize(uRight * at.x + uUp * at.y - uBack);
}
`;

// Spheres come first in the list of primitives, cylinders follow.
export const PRIMITIVES = `
uniform sampler2D uPrimitives; // three texels for each
uniform int uSpheres;
vec4 fetchRow(sampler2D table, int i) { return texelFetch(table, ivec2(i & 2047, i >> 11), 0); }

// Both intersections give the distances at which a line enters and leaves.
// They stay exact for small things far away (Haines et al., "Precision
// improvements for ray/sphere intersection", Ray Tracing Gems 2019).
bool meetSphere(vec3 o, vec3 d, vec3 center, float r, out vec2 t) {
  vec3 f = o - center;
  float b = -dot(f, d);
  vec3 nearest = f + b * d;
  float h = r * r - dot(nearest, nearest);
  if (h < 0.0) return false;
  h = sqrt(h);
  t = vec2(b - h, b + h);
  return true;
}

// A cylinder with flat ends. \`ends\` tells which of both points are on an end.
bool meetCylinder(vec3 o, vec3 d, vec3 a, vec3 b, float r, out vec2 t, out bvec2 ends) {
  vec3 axis = b - a;
  float height = length(axis);
  axis /= height;
  vec3 f = o - a;
  float oz = dot(f, axis);
  float dz = dot(d, axis);
  vec3 op = f - oz * axis;
  vec3 dp = d - dz * axis;
  float dd = max(dot(dp, dp), 1e-12);
  float middle = -dot(op, dp) / dd;
  vec3 nearest = op + middle * dp;
  float h = r * r - dot(nearest, nearest);
  if (h < 0.0) return false;
  h = sqrt(h / dd);
  vec2 side = vec2(middle - h, middle + h);
  float inverse = 1.0 / (abs(dz) < 1e-9 ? 1e-9 : dz);
  vec2 slab = vec2(-oz, height - oz) * inverse;
  if (slab.x > slab.y) slab = slab.yx;
  t = vec2(max(side.x, slab.x), min(side.y, slab.y));
  ends = bvec2(slab.x > side.x, slab.y < side.y);
  return t.x < t.y;
}

vec3 cylinderNormal(vec3 p, vec3 d, vec3 a, vec3 b, bool isEnd, bool isLeaving) {
  vec3 axis = normalize(b - a);
  if (isEnd) return (dot(d, axis) > 0.0) == isLeaving ? axis : -axis;
  vec3 f = p - a;
  return normalize(f - dot(f, axis) * axis);
}

// The first point of a primitive on a ray that starts outside of it.
bool meetPrimitive(int id, vec3 o, vec3 d, out float t, out vec3 normal) {
  vec4 a = fetchRow(uPrimitives, 3 * id);
  vec2 both;
  if (id < uSpheres) {
    if (!meetSphere(o, d, a.xyz, a.w, both) || both.x < 0.0) return false;
    t = both.x;
    normal = (o + t * d - a.xyz) / a.w;
    return true;
  }
  vec3 b = fetchRow(uPrimitives, 3 * id + 1).xyz;
  bvec2 ends;
  if (!meetCylinder(o, d, a.xyz, b, a.w, both, ends) || both.x < 0.0) return false;
  t = both.x;
  normal = cylinderNormal(o + t * d, d, a.xyz, b, ends.x, false);
  return true;
}
`;

// What a point on a primitive is made of.
export const SURFACES = `
uniform sampler2D uPalette; // three texels for each look
const int PLASTIC = 0;
const int METAL = 1;
const int GLASS = 2;
const int THIN = 3;
struct Surface {
  vec3 normal;
  vec3 color;       // of the body; for metals, of the reflection
  int kind;
  float roughness;
  float coat;       // share of the surface under a clear coat
  float coatRoughness;
  float index;      // of refraction
};

uint scramble(uint x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
float cornerNoise(ivec3 cell) {
  uint x = scramble(uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u ^ uint(cell.z) * 83492791u);
  return float(x >> 8) / 16777216.0;
}
float noise(vec3 p) {
  vec3 cell = floor(p);
  vec3 f = p - cell;
  f = f * f * (3.0 - 2.0 * f);
  ivec3 i = ivec3(cell);
  vec4 low = vec4(cornerNoise(i), cornerNoise(i + ivec3(1, 0, 0)), cornerNoise(i + ivec3(0, 1, 0)),
    cornerNoise(i + ivec3(1, 1, 0)));
  i.z += 1;
  vec4 high = vec4(cornerNoise(i), cornerNoise(i + ivec3(1, 0, 0)), cornerNoise(i + ivec3(0, 1, 0)),
    cornerNoise(i + ivec3(1, 1, 0)));
  vec4 plane = mix(low, high, f.z);
  vec2 line = mix(plane.xy, plane.zw, f.y);
  return mix(line.x, line.y, f.x);
}

void readLook(int look, inout Surface s) {
  vec4 color = fetchRow(uPalette, 2 * look);
  vec4 finish = fetchRow(uPalette, 2 * look + 1);
  s.color = color.rgb;
  s.kind = int(color.w);
  s.roughness = finish.x;
  s.coat = finish.y;
  s.coatRoughness = finish.z;
  s.index = finish.w;
}

const float SEAM = 0.045; // width of the joint between two parts, in angstrom

Surface surfaceOf(int id, vec3 p, vec3 normal) {
  vec4 a = fetchRow(uPrimitives, 3 * id);
  vec4 b = fetchRow(uPrimitives, 3 * id + 1);
  int looks = int(b.w);
  Surface s;
  s.normal = normal;
  if (id < uSpheres) {
    readLook(looks & 1023, s);
  } else {
    vec3 axis = b.xyz - a.xyz;
    float height = length(axis);
    axis /= height;
    float z = dot(p - a.xyz, axis);
    readLook(z < 0.5 * height ? looks & 1023 : looks >> 10, s);
    // Parts of a model are plugged together. Their edges are rounded, and
    // little light gets into the gap.
    int seams = int(fetchRow(uPrimitives, 3 * id + 2).z);
    float gap = 1e9;
    float side = 0.0;
    if ((seams & 1) != 0) { gap = z; side = -1.0; }
    if ((seams & 2) != 0 && height - z < gap) { gap = height - z; side = 1.0; }
    if ((seams & 4) != 0 && abs(z - 0.5 * height) < gap) {
      gap = abs(z - 0.5 * height);
      side = z < 0.5 * height ? 1.0 : -1.0;
    }
    float depth = square(1.0 - smoothstep(0.0, SEAM, gap));
    if (depth > 0.0 && abs(dot(normal, axis)) < 0.5) {
      s.normal = normalize(normal + 0.7 * depth * side * axis);
      s.color *= 1.0 - 0.6 * depth;
      s.roughness = mix(s.roughness, 0.8, depth);
      s.coat *= 1.0 - depth;
    }
  }
  if (s.kind == PLASTIC || s.kind == METAL) {
    // Fingers, dust and the mold: no surface is equally smooth everywhere,
    // and no two parts are the same.
    float own = float(scramble(uint(id) + 77u) >> 8) / 16777216.0;
    vec3 q = p + 31.0 * own;
    float uneven = 0.6 * noise(3.1 * q) + 0.4 * noise(9.7 * q) - 0.5;
    s.roughness = clamp(s.roughness * (1.0 + 0.5 * uneven + 0.16 * (own - 0.5)), 0.03, 1.0);
    s.coatRoughness = clamp(s.coatRoughness * (1.0 + 0.9 * uneven), 0.02, 1.0);
    s.color = pow(max(s.color, vec3(1e-4)), vec3(1.0 + 0.09 * (own - 0.5)));
  }
  return s;
}
`;

// Light in the studio: a large bright room and three soft boxes, all of them
// so far away that only directions count.
export const STUDIO = `
uniform mat3 uStudio;
uniform vec3 uBoxDirection[3], uBoxRight[3], uBoxUp[3]; // in the studio
uniform vec2 uBoxSize[3];   // half width and height at distance 1
uniform vec3 uBoxColor[3];
uniform vec3 uRoomBack, uRoomFront, uRoomTop, uGround;
uniform vec3 uBackdropLow, uBackdropHigh, uGlow;

// Only the shadows end at the sphere. The table itself still extends
// beneath the entire scene, even when two views share it.
uniform bool uLocal;
uniform vec3 uCenter;
uniform float uRadius, uTableRadius;
float shadowWeight(vec3 p) {
  return uLocal ? 1.0 - smoothstep(0.8 * uRadius, uRadius, distance(p, uCenter)) : 1.0;
}

// A soft box is brighter in the middle, and its corners are round.
float boxShape(vec2 at) {
  vec2 q = at * at;
  float edge = sqrt(sqrt(dot(q, q)));
  return (1.0 - smoothstep(0.82, 1.0, edge)) * (1.0 - 0.35 * dot(q, vec2(0.5)));
}
float boxAt(int i, vec3 w) {
  float z = dot(w, uBoxDirection[i]);
  if (z <= 0.0) return 0.0;
  return boxShape(vec2(dot(w, uBoxRight[i]), dot(w, uBoxUp[i])) / (z * uBoxSize[i]));
}
// The room is bright behind the model and above it, and dark around the
// camera: without something dark to reflect, metal does not look like metal.
vec3 room(vec3 w) {
  vec3 wall = mix(uRoomBack, uRoomFront, smoothstep(-0.75, 0.35, w.z));
  vec3 above = mix(wall, uRoomTop, smoothstep(0.15, 0.95, w.y));
  return mix(uGround, above, smoothstep(-0.12, 0.02, w.y));
}
// What only the camera sees behind everything.
vec3 backdrop(vec3 w, vec2 place) {
  vec2 from = (place - vec2(0.5, 0.55)) * vec2(1.0, 1.15);
  return mix(uBackdropLow, uBackdropHigh, smoothstep(0.0, 0.5, w.y)) + uGlow * exp(-5.0 * dot(from, from));
}
`;

// Reflection by surfaces of many small mirrors (GGX: Walter et al. 2007), the
// light that these pass on to each other (Turquin, "Practical multiple
// scattering compensation for microfacet models", 2019), a clear coat above
// and the colored body below. A layer takes from the light below it exactly
// what it reflects itself, so nothing is lost or invented.
export const MATERIALS = `
uniform sampler2D uAlbedo; // see albedo.js
vec2 fetchAlbedo(float cosine, float roughness) {
  return textureLod(uAlbedo, (vec2(cosine, roughness) * 31.0 + 0.5) / 32.0, 0.0).rg;
}
float normalReflectance(float index) { return square((index - 1.0) / (index + 1.0)); }

// The share of light that a layer reflects in all directions together.
// \`gain\` accounts for repeated reflection.
vec3 layerAlbedo(vec3 f0, float cosine, float roughness, out vec3 gain) {
  vec2 split = fetchAlbedo(cosine, roughness);
  float grazing = min(1.0, 50.0 * f0.g);
  gain = 1.0 + f0 * (1.0 / (split.x + split.y) - 1.0);
  return min((f0 * split.x + grazing * split.y) * gain, vec3(1.0));
}

float lobe(float alpha, float nh) {
  float a2 = alpha * alpha;
  return a2 / (PI * square((nh * a2 - nh) * nh + 1.0));
}
// Shadowing and masking of the small mirrors, divided by 4 nl nv.
float visibility(float alpha, float nl, float nv) {
  float a2 = alpha * alpha;
  float l = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  float v = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  return 0.5 / max(l + v, 1e-7);
}
vec3 fresnel(vec3 f0, float cosine) {
  float grazing = min(1.0, 50.0 * f0.g);
  return f0 + (grazing - f0) * pow(max(1.0 - cosine, 0.0), 5.0);
}
// The normal of a small mirror that is seen from v, as in albedo.js. The
// surface lies in x and y.
vec3 visibleMirror(vec3 v, float alpha, vec2 u) {
  vec3 flat_ = normalize(vec3(alpha * v.xy, v.z));
  float angle = 2.0 * PI * u.x;
  float up = (1.0 - u.y) * (1.0 + flat_.z) - flat_.z;
  float r = sqrt(clamp(1.0 - up * up, 0.0, 1.0));
  vec3 h = vec3(r * cos(angle), r * sin(angle), up) + flat_;
  return normalize(vec3(alpha * h.xy, h.z));
}
`;

// Glass. `thinGlass` is a pane whose thickness does not matter: the share of
// light that it reflects, with all reflections between its two sides.
export const GLASSES = `
float fresnelGlass(float cosine, float index) {
  float s2 = (1.0 - cosine * cosine) / (index * index);
  if (s2 >= 1.0) return 1.0;
  float other = sqrt(1.0 - s2);
  float p = (index * cosine - other) / (index * cosine + other);
  float s = (cosine - index * other) / (cosine + index * other);
  return 0.5 * (p * p + s * s);
}
float thinGlass(float cosine, float index) {
  float f = fresnelGlass(min(cosine, 1.0), index);
  return 2.0 * f / (1.0 + f);
}
vec3 studioLight(vec3 w) {
  return room(w) + boxAt(0, w) * uBoxColor[0] + boxAt(1, w) * uBoxColor[1] + boxAt(2, w) * uBoxColor[2];
}
`;

// Triangles, four texels for each: three corners with a normal in the fourth
// number, and the look.
export const FACES = `
uniform sampler2D uFaces;
vec3 cornerNormal(float code) {
  int bits = int(code);
  vec2 p = vec2(bits & 4095, bits >> 12) / 4095.0 * 2.0 - 1.0;
  vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0);
  return normalize(n);
}
`;

export const RANDOM = `
// Numbers that differ much between neighbors on the screen (Jimenez, "Next
// generation post processing in Call of Duty: Advanced Warfare", 2014).
float spread(vec2 pixel, int frame) {
  pixel += 5.588238 * float(frame & 63);
  return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}
vec2 spiral(int i, int count, float turn) {
  float angle = 2.39996323 * float(i) + 2.0 * PI * turn;
  return sqrt((float(i) + 0.5) / float(count)) * vec2(cos(angle), sin(angle));
}
`;

// Directions on a square, with the zenith of the studio in the middle.
export const OCTAHEDRON = `
vec2 toSquare(vec3 w) {
  vec2 p = w.xz / (abs(w.x) + abs(w.y) + abs(w.z));
  if (w.y < 0.0) p = (1.0 - abs(p.yx)) * vec2(p.x < 0.0 ? -1.0 : 1.0, p.y < 0.0 ? -1.0 : 1.0);
  return 0.5 + 0.5 * p;
}
vec3 fromSquare(vec2 at) {
  vec2 p = 2.0 * at - 1.0;
  vec3 w = vec3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y);
  if (w.y < 0.0) w.xz = (1.0 - abs(w.zx)) * vec2(w.x < 0.0 ? -1.0 : 1.0, w.z < 0.0 ? -1.0 : 1.0);
  return normalize(w);
}
`;
