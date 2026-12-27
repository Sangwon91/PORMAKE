// Shaders for the picture while something moves. Every primitive is a small
// box or square whose pixels are intersected exactly. The first pass only
// notes which primitive a pixel shows; everything else follows from that.

import {
  CAMERA, FACES, GLASSES, HEAD, MATERIALS, OCTAHEDRON, PRIMITIVES, RANDOM, STUDIO, SURFACES,
} from "./glsl-common.js";
import { TRACE } from "./glsl-path.js";

export const PRIMITIVE_VERTEX = `${HEAD}${PRIMITIVES}
uniform sampler2D uPalette;
uniform mat4 uProjection;
uniform vec3 uEye, uBack;
uniform bool uParallel;
uniform int uFirst;    // of the primitives that are drawn
uniform int uKept;     // 1 for what is not of glass, 2 for glass, 3 for both
flat out int vId;
void main() {
  int id = uFirst + gl_InstanceID;
  vId = id;
  vec4 a = fetchRow(uPrimitives, 3 * id);
  vec4 b = fetchRow(uPrimitives, 3 * id + 1);
  bool isGlass = fetchRow(uPalette, 2 * (int(b.w) & 1023)).w > 1.5;
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  if ((uKept & (isGlass ? 2 : 1)) == 0) return;
  if (id < uSpheres) {
    // A square around the cone of rays that touch the sphere.
    vec3 toward = uParallel ? -uBack : a.xyz - uEye;
    float d = length(toward);
    float r = a.w;
    if (!uParallel) {
      if (d <= r) return;
      r *= d / sqrt(d * d - r * r);
    }
    toward /= d;
    vec3 right = normalize(abs(toward.z) < 0.9 ? cross(toward, vec3(0, 0, 1)) : cross(toward, vec3(1, 0, 0)));
    vec3 up = cross(right, toward);
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    gl_Position = uProjection * vec4(a.xyz + r * (corner.x * right + corner.y * up), 1.0);
    return;
  }
  // The far sides of a box, so that a camera inside of it still sees it.
  int bit = 1 << gl_VertexID;
  vec3 corner = vec3((0x287a & bit) != 0, (0x02af & bit) != 0, (0x31e3 & bit) != 0);
  vec3 axis = b.xyz - a.xyz;
  vec3 toward = uParallel ? uBack : uEye - a.xyz;
  vec3 right = cross(axis, toward);
  if (dot(right, right) < 1e-10) right = cross(axis, abs(axis.x) < abs(axis.y) ? vec3(1, 0, 0) : vec3(0, 1, 0));
  right = normalize(right);
  vec3 up = normalize(cross(axis, right));
  vec3 p = a.xyz + corner.z * axis + a.w * ((2.0 * corner.x - 1.0) * right + (2.0 * corner.y - 1.0) * up);
  gl_Position = uProjection * vec4(p, 1.0);
}`;

export const PRIMITIVE_FRAGMENT = `${HEAD}${CAMERA}${PRIMITIVES}
uniform vec2 uSize, uCorner;
uniform mat4 uProjection;
flat in int vId;
#if defined(OUTPUT_COLOR)
uniform sampler2D uPalette;
out vec4 result;
#elif !defined(OUTPUT_NOTHING)
out uint result;
#endif
void main() {
  vec3 o, d, normal;
  float t;
  cameraRay((gl_FragCoord.xy - uCorner) / uSize, o, d);
  if (!meetPrimitive(vId, o, d, t, normal)) discard;
#ifdef MIDDLE
  // Half way through: seen from any side, a ball hides what a disk through its
  // middle hides, not one through its top (Woo, "The shadow depth map
  // revisited", 1992).
  vec4 start = fetchRow(uPrimitives, 3 * vId);
  vec3 axis = vId < uSpheres ? vec3(0.0) : normalize(fetchRow(uPrimitives, 3 * vId + 1).xyz - start.xyz);
  vec3 across = d - dot(d, axis) * axis;
  t += clamp(dot(start.xyz - o, across) / max(dot(across, across), 1e-6) - t, 0.0, 2.0 * start.w);
#endif
  vec3 p = o + t * d;
  vec4 at = uProjection * vec4(p, 1.0);
  gl_FragDepth = 0.5 + 0.5 * at.z / at.w;
#if defined(OUTPUT_COLOR)
  vec4 a = fetchRow(uPrimitives, 3 * vId);
  vec4 b = fetchRow(uPrimitives, 3 * vId + 1);
  int looks = int(b.w);
  bool isFirst = vId < uSpheres || distance(p, a.xyz) < distance(p, b.xyz);
  result = vec4(sqrt(fetchRow(uPalette, 2 * (isFirst ? looks & 1023 : looks >> 10)).rgb), 1.0);
#elif !defined(OUTPUT_NOTHING)
  result = uint(vId + 1);
#endif
}`;

// Panes of thin glass. The light that they add and the logarithms of what they
// let through are summed up, so their order does not matter.
export const PANE_VERTEX = `${HEAD}${PRIMITIVES}${FACES}
uniform mat4 uProjection;
flat out int vLook;
out vec3 vPoint, vNormal;
void main() {
  int face = gl_VertexID / 3;
  vec4 corner = fetchRow(uFaces, 4 * face + gl_VertexID % 3);
  vLook = int(fetchRow(uFaces, 4 * face + 3).x);
  vPoint = corner.xyz;
  vNormal = cornerNormal(corner.w);
  gl_Position = uProjection * vec4(corner.xyz, 1.0);
}`;
const PANE = `
uniform sampler2D uPalette;
uniform vec3 uEye, uBack;
uniform bool uParallel;
flat in int vLook;
in vec3 vPoint, vNormal;
layout(location = 0) out vec4 hidden;
vec3 paneAt(out vec3 d, out vec3 n, out float share) {
  d = uParallel ? -uBack : normalize(vPoint - uEye);
  n = normalize(vNormal);
  if (dot(n, d) > 0.0) n = -n;
  share = thinGlass(-dot(n, d), texelFetch(uPalette, ivec2((2 * vLook + 1) & 2047, (2 * vLook + 1) >> 11), 0).w);
  return -log(max(vec3(1e-3), (1.0 - share) * texelFetch(uPalette, ivec2((2 * vLook) & 2047, (2 * vLook) >> 11), 0).rgb));
}
`;
export const PANE_FRAGMENT = `${HEAD}${STUDIO}${GLASSES}${PANE}
layout(location = 1) out vec4 added;
void main() {
  vec3 d, n;
  float share;
  hidden = vec4(paneAt(d, n, share), 0.0);
  added = vec4(share * studioLight(uStudio * reflect(d, n)), 0.0);
}`;
// The same as seen from a light, and spheres of glass, which gather the light
// in some places and leave the others darker.
export const PANE_SHADE = `${HEAD}${STUDIO}${GLASSES}${PANE}
void main() {
  vec3 d, n;
  float share;
  hidden = vec4(paneAt(d, n, share), 0.0);
}`;
export const GLASS_SHADE = `${HEAD}${CAMERA}${PRIMITIVES}
uniform vec2 uSize;
uniform sampler2D uPalette;
flat in int vId;
out vec4 hidden;
void main() {
  vec3 o, d, normal;
  float t;
  cameraRay(gl_FragCoord.xy / uSize, o, d);
  if (!meetPrimitive(vId, o, d, t, normal)) discard;
  hidden = vec4(-log(0.45 * fetchRow(uPalette, 2 * (int(fetchRow(uPrimitives, 3 * vId + 1).w) & 1023)).rgb), 0.0);
}`;
// Lays the panes over the picture. If they are spread evenly along the way,
// this is how much of their own light passes those in front of them.
export const PANES_OVER = `${HEAD}
uniform sampler2D uColor, uHidden, uAdded;
out vec4 result;
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  result = texelFetch(uColor, pixel, 0);
  vec3 depth = texelFetch(uHidden, pixel, 0).rgb;
  if (depth.g <= 0.0) return;
  vec3 through = exp(-depth);
  result.rgb = result.rgb * through + texelFetch(uAdded, pixel, 0).rgb * (1.0 - through) / max(depth, vec3(1e-4));
  result.a = 1.0 - (1.0 - result.a) * brightness(through);
}`;

const NORMALS = `
uint packNormal(vec3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0);
  return packSnorm2x16(n.xy);
}
vec3 unpackNormal(uint bits) {
  vec2 p = unpackSnorm2x16(bits);
  vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0);
  return normalize(n);
}
const uint TABLE = 0xffffffffu;
`;

// Distance, direction and number of what each pixel shows, the table included.
export const GEOMETRY = `${HEAD}${CAMERA}${PRIMITIVES}${NORMALS}
uniform usampler2D uIds;
uniform vec2 uSize;
uniform vec4 uTable; // normal and height
uniform bool uHasTable;
out uvec4 result;
void main() {
  vec3 o, d, normal;
  float t;
  cameraRay(gl_FragCoord.xy / uSize, o, d);
  uint id = texelFetch(uIds, ivec2(gl_FragCoord.xy), 0).r;
  result = uvec4(0u);
  if (id > 0u && meetPrimitive(int(id) - 1, o, d, t, normal)) {
    result = uvec4(packNormal(normal), floatBitsToUint(t), id, 0u);
  } else if (uHasTable && dot(uTable.xyz, d) < -1e-4) {
    t = (uTable.w - dot(uTable.xyz, o)) / dot(uTable.xyz, d);
    if (t > 0.0) result = uvec4(packNormal(uTable.xyz), floatBitsToUint(t), TABLE, 0u);
  }
}`;

// Ambient occlusion by what is on the screen, for the corners between parts
// that touch: how far the sky is open in slices around the direction of view
// (Jimenez et al., "Practical realtime strategies for accurate indirect
// occlusion", 2016).
export const OCCLUSION = `${HEAD}${CAMERA}${NORMALS}${RANDOM}
uniform usampler2D uGeometry;
uniform vec2 uSize; // of the geometry
uniform float uReach;
uniform int uFrame;
out vec4 result;
const int SLICES = 2;
const int STEPS = 6;
void main() {
  ivec2 pixel = min(2 * ivec2(gl_FragCoord.xy) + ivec2(uFrame & 1, (uFrame >> 1) & 1), ivec2(uSize) - 1);
  uvec4 here = texelFetch(uGeometry, pixel, 0);
  result = vec4(1.0);
  if (here.z == 0u) return;
  vec3 o, d;
  cameraRay((vec2(pixel) + 0.5) / uSize, o, d);
  float t = uintBitsToFloat(here.y);
  vec3 p = o + t * d;
  vec3 v = -d;
  vec3 n = unpackNormal(here.x);
  float reach = min(uReach * uSize.y * 0.5 / (uTan.y * (uParallel ? 1.0 : t)), 0.25 * uSize.y);
  if (reach < 1.5) return;
  float turn = spread(gl_FragCoord.xy, uFrame);
  float start = spread(gl_FragCoord.yx + 17.0, uFrame);
  float sum = 0.0;
  for (int i = 0; i < SLICES; i += 1) {
    float angle = PI * (float(i) + turn) / float(SLICES);
    vec2 along = vec2(cos(angle), sin(angle));
    vec3 line = along.x * uRight + along.y * uUp;
    vec3 side = normalize(cross(line, v));
    vec3 inPlane = n - side * dot(n, side);
    float weight = length(inPlane);
    vec3 tangent = line - v * dot(line, v);
    float tilt = (dot(tangent, inPlane) < 0.0 ? -1.0 : 1.0) * acos(clamp(dot(inPlane, v) / max(weight, 1e-4), -1.0, 1.0));
    for (int s = 0; s < 2; s += 1) {
      float way = s == 0 ? -1.0 : 1.0;
      float horizon = -1.0;
      for (int k = 0; k < STEPS; k += 1) {
        float far = square((float(k) + start) / float(STEPS)) * reach + 1.0;
        ivec2 other = pixel + ivec2(round(way * far * along));
        if (any(lessThan(other, ivec2(0))) || any(greaterThanEqual(other, ivec2(uSize)))) break;
        uvec4 there = texelFetch(uGeometry, other, 0);
        if (there.z == 0u) continue;
        vec3 oo, dd;
        cameraRay((vec2(other) + 0.5) / uSize, oo, dd);
        vec3 f = oo + uintBitsToFloat(there.y) * dd - p;
        float l = length(f);
        horizon = max(horizon, mix(-1.0, dot(f, v) / l, 1.0 - smoothstep(0.5 * uReach, uReach, l)));
      }
      float open = tilt + clamp(way * acos(horizon) - tilt, -0.5 * PI, 0.5 * PI);
      sum += weight * 0.25 * (-cos(2.0 * open - tilt) + cos(tilt) + 2.0 * open * sin(tilt));
    }
  }
  result = vec4(clamp(sum / float(SLICES), 0.0, 1.0));
}`;

// Averages the noise of the occlusion among neighbors at the same depth.
export const SMOOTH_OCCLUSION = `${HEAD}
uniform usampler2D uGeometry;
uniform sampler2D uOcclusion;
uniform int uFrame;
out vec4 result;
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(uOcclusion, 0);
  ivec2 shift = ivec2(uFrame & 1, (uFrame >> 1) & 1);
  uvec4 here = texelFetch(uGeometry, 2 * pixel + shift, 0);
  float t = uintBitsToFloat(here.y);
  vec2 sum = vec2(0.0);
  for (int y = -2; y < 2; y += 1) {
    for (int x = -2; x < 2; x += 1) {
      ivec2 other = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
      uvec4 there = texelFetch(uGeometry, 2 * other + shift, 0);
      if (there.z == 0u) continue;
      float weight = max(1e-3, 1.0 - abs(uintBitsToFloat(there.y) - t) / (0.01 * t));
      sum += weight * vec2(texelFetch(uOcclusion, other, 0).r, 1.0);
    }
  }
  result = vec4(here.z == 0u ? 1.0 : sum.x / sum.y);
}`;

// The studio as rough surfaces reflect it, for every direction, then as the
// table does, and in the last layer what arrives on a matte surface. The room
// is in the red channel, one box in each of the others, because their shadows
// are different.
export const STUDIO_LAYERS = 9;
const [TABLE_LAYER, MATTE_LAYER] = [STUDIO_LAYERS - 2, STUDIO_LAYERS - 1];
export const STUDIO_MAP = `${HEAD}${STUDIO}${OCTAHEDRON}${MATERIALS}
uniform int uLayer;
uniform vec2 uSize;
uniform float uTableRoughness, uTableIndex;
out vec4 result;
const int SAMPLES = 256;

// The same as below for the table. It is seen at a slant, where a round lobe
// would be wrong, but always from above, so that a direction is enough. The
// folds of the square would show here, so this layer has the angle around the
// table in x, with its ends toward the camera, and the height in y.
vec4 tableMirror(vec2 at) {
  if (uTableIndex <= 1.0) return vec4(0.0);
  float nv = max(0.02, at.y);
  float alpha = square(uTableRoughness);
  vec3 f0 = vec3(normalReflectance(uTableIndex));
  float around = 2.0 * PI * (at.x - 0.5);
  vec3 v = vec3(sqrt(1.0 - nv * nv) * vec2(-sin(around), cos(around)), nv);
  float sum = 0.0;
  float total = 0.0;
  for (int i = 0; i < SAMPLES; i += 1) {
    vec3 h = visibleMirror(v, alpha, vec2(fract(0.618034 * float(i)), (float(i) + 0.5) / float(SAMPLES)));
    vec3 l = reflect(-v, h);
    if (l.z <= 0.0) continue;
    float weight = fresnel(f0, dot(v, h)).g * visibility(alpha, l.z, nv) * l.z;
    sum += weight * brightness(room(l.xzy));
    total += weight;
  }
  vec3 boxes = vec3(0.0);
  for (int k = 0; k < 3; k += 1) {
    ivec2 steps = ivec2(ceil(uBoxSize[k] / 0.0125)); // the lobe is narrow from side to side
    for (int i = 0; i < steps.x * steps.y; i += 1) {
      vec2 at = 2.0 * (vec2(i % steps.x, i / steps.x) + 0.5) / vec2(steps) - 1.0;
      vec3 w = uBoxDirection[k] + at.x * uBoxSize[k].x * uBoxRight[k] + at.y * uBoxSize[k].y * uBoxUp[k];
      float share = 4.0 * uBoxSize[k].x * uBoxSize[k].y / (float(steps.x * steps.y) * pow(dot(w, w), 1.5));
      vec3 l = normalize(w).xzy;
      if (l.z <= 0.0) continue;
      vec3 h = normalize(l + v);
      boxes[k] += boxAt(k, l.xzy) * share * l.z * lobe(alpha, h.z) * visibility(alpha, l.z, nv) * fresnel(f0, dot(v, h)).g;
    }
  }
  vec2 split = fetchAlbedo(nv, uTableRoughness);
  return vec4(sum / total, boxes / (f0.g * split.x + split.y));
}

void main() {
  if (uLayer == ${TABLE_LAYER}) {
    result = tableMirror(gl_FragCoord.xy / uSize);
    return;
  }
  vec3 n = fromSquare(gl_FragCoord.xy / uSize);
  vec3 right = normalize(abs(n.y) < 0.9 ? cross(vec3(0, 1, 0), n) : cross(vec3(1, 0, 0), n));
  vec3 up = cross(n, right);
  bool isMatte = uLayer == ${MATTE_LAYER};
  float alpha = square(0.1 + 0.15 * float(uLayer));
  vec4 sum = vec4(0.0);
  float total = 0.0;
  for (int i = 0; i < SAMPLES; i += 1) {
    float u = (float(i) + 0.5) / float(SAMPLES);
    float angle = 2.39996323 * float(i);
    float z = isMatte ? sqrt(1.0 - u) : sqrt((1.0 - u) / (1.0 + (alpha * alpha - 1.0) * u));
    float s = sqrt(max(0.0, 1.0 - z * z));
    vec3 w = s * cos(angle) * right + s * sin(angle) * up + z * n;
    float weight = 1.0;
    if (!isMatte) {
      w = 2.0 * z * w - n;
      weight = dot(w, n);
      if (weight <= 0.0) continue;
    }
    sum += weight * vec4(brightness(room(w)), boxAt(0, w), boxAt(1, w), boxAt(2, w));
    total += weight;
  }
  result = sum / total;
  if (uLayer < 2) return;
  // Few of the wide samples meet a box, so its light is summed over its area.
  vec3 boxes = vec3(0.0);
  for (int i = 0; i < 256; i += 1) {
    vec2 at = (vec2(i & 15, i >> 4) + 0.5) / 8.0 - 1.0;
    for (int k = 0; k < 3; k += 1) {
      vec3 w = uBoxDirection[k] + at.x * uBoxSize[k].x * uBoxRight[k] + at.y * uBoxSize[k].y * uBoxUp[k];
      float share = uBoxSize[k].x * uBoxSize[k].y / (64.0 * pow(dot(w, w), 1.5));
      w = normalize(w);
      float slope = dot(w, n);
      if (slope <= 0.0) continue;
      float nh2 = square(dot(normalize(w + n), n));
      float lobe = isMatte ? 1.0 / PI : 0.25 * alpha * alpha / (PI * square(1.0 + (alpha * alpha - 1.0) * nh2)) * float(SAMPLES) / total;
      boxes[k] += boxAt(k, w) * slope * lobe * share;
    }
  }
  result.gba = boxes;
}`;

// How much of the sky every sphere sees, by looking at the model from one
// direction after the other. Four numbers for each sphere tell how much and
// from where (spherical harmonics), and the color of what is in the way.
export const PROBES = `${HEAD}${PRIMITIVES}
uniform sampler2D uDepth, uColors;
uniform mat4 uProjection;
uniform vec3 uToward;    // the direction it is seen from
uniform vec3 uRight, uUp;
uniform float uBias;
layout(location = 0) out vec4 open;
layout(location = 1) out vec4 closed;
vec3 toLight(vec3 shown) { return shown * shown; }
void main() {
  int id = int(gl_FragCoord.y) * 2048 + int(gl_FragCoord.x);
  if (id >= uSpheres) discard;
  vec4 sphere = fetchRow(uPrimitives, 3 * id);
  float seen = 0.0;
  vec4 color = vec4(0.0);
  for (int i = 0; i < 4; i += 1) {
    vec2 at = vec2(i & 1, i >> 1) - 0.5;
    vec3 p = sphere.xyz + sphere.w * (uToward * 0.75 + at.x * uRight + at.y * uUp);
    vec3 q = 0.5 + 0.5 * (uProjection * vec4(p + uBias * uToward, 1.0)).xyz;
    if (any(lessThan(q, vec3(0))) || any(greaterThan(q, vec3(1))) || textureLod(uDepth, q.xy, 0.0).r >= q.z) seen += 0.25;
    else color += 0.25 * vec4(toLight(textureLod(uColors, q.xy, 0.0).rgb), 1.0);
  }
  open = seen * vec4(0.282095, 0.488603 * uToward);
  closed = color;
}`;

// The model seen from below, as heights above the table and how much of each
// cell is covered.
export const UNDERSIDE = `${HEAD}
uniform sampler2D uDepth;
uniform float uCell;  // pixels of the depth for each cell
uniform float uSpan;  // height of the space that the depth covers
uniform float uLowest;
out vec4 result;
void main() {
  ivec2 corner = ivec2(gl_FragCoord.xy) * int(uCell);
  vec2 sum = vec2(0.0);
  for (int i = 0; i < int(uCell * uCell); i += 1) {
    float depth = texelFetch(uDepth, corner + ivec2(i % int(uCell), i / int(uCell)), 0).r;
    if (depth < 1.0) sum += vec2(1.0, depth * uSpan - uLowest);
  }
  result = vec4(sum.x / square(uCell), sum.x > 0.0 ? sum.y / sum.x : 1e3, 0.0, 1.0);
}`;

// What share of the room's light the model keeps from the table. Each covered
// cell blocks the light like a small ceiling at its height.
export const TABLE_SHADE = `${HEAD}
uniform sampler2D uUnderside;
uniform float uHalf;  // half width of the area that the underside covers
uniform float uReach; // the same for the result
uniform vec2 uSize;
out vec4 result;
void main() {
  ivec2 cells = textureSize(uUnderside, 0);
  float cell = 2.0 * uHalf / float(cells.x);
  vec2 here = (2.0 * gl_FragCoord.xy / uSize - 1.0) * uReach;
  float sum = 0.0;
  for (int y = 0; y < cells.y; y += 1) {
    for (int x = 0; x < cells.x; x += 1) {
      vec2 one = texelFetch(uUnderside, ivec2(x, y), 0).rg;
      if (one.x == 0.0) continue;
      vec2 f = (vec2(x, y) + 0.5) * cell - uHalf - here;
      float h2 = square(max(one.y, 0.7 * cell));
      sum += one.x * h2 / square(h2 + dot(f, f));
    }
  }
  result = vec4(min(1.0, sum * cell * cell / PI));
}`;

// How much smaller the second map of each shadow is.
export const SMALLER = 4;
const LIGHTING = `${MATERIALS}${OCTAHEDRON}${RANDOM}
uniform sampler2DArray uStudioMap;
uniform sampler2DArray uShadows; // of the three boxes, and smaller ones side by side
const float SMALLER = ${SMALLER}.0;
uniform vec3 uShadowRight[3], uShadowUp[3], uShadowToward[3]; // in the model
uniform vec4 uShadowSphere[3]; // center and radius when the map was drawn
uniform sampler2D uOpen, uClosed; // of the probes
uniform float uProbeWeight;
uniform vec3 uRoomTint, uMeanLight;
uniform int uFrame;

vec4 studioAt(vec3 w, float roughness) {
  float layer = clamp((roughness - 0.1) / 0.15, 0.0, 6.0);
  vec2 at = toSquare(w);
  vec4 soft = mix(textureLod(uStudioMap, vec3(at, floor(layer)), 0.0), textureLod(uStudioMap, vec3(at, min(6.0, floor(layer) + 1.0)), 0.0),
    fract(layer));
  if (roughness >= 0.1) return soft;
  vec4 sharp = vec4(brightness(room(w)), boxAt(0, w), boxAt(1, w), boxAt(2, w));
  return mix(sharp, soft, smoothstep(0.04, 0.1, roughness));
}

// Height of the model above a place, as seen from the light; far below where
// there is nothing. The smaller map serves for wide looks, which would be slow
// in the large one. Number 3 is the lowest part under the main light, which has
// a smaller map only.
float topAt(int i, vec2 place, bool isWide, float radius) {
  if (any(greaterThanEqual(abs(place), vec2(radius)))) return -1e6;
  vec2 at = 0.5 + 0.5 * place / radius;
  float depth = textureLod(uShadows, isWide ? vec3((at + vec2(i, 0)) / SMALLER, 3) : vec3(at, i), 0.0).r;
  return depth > 0.0 && depth < 1.0 ? radius * (1.0 - 2.0 * depth) : -1e6;
}

// Which of the 5 x 5 parts of a light lie within a rectangle.
int partsWithin(vec2 low, vec2 high, vec2 shift) {
  ivec2 a = ivec2(clamp(ceil(2.5 + 2.5 * low - shift), 0.0, 5.0));
  ivec2 b = ivec2(clamp(ceil(2.5 + 2.5 * high - shift), 0.0, 5.0));
  return ((1 << b.x) - (1 << a.x)) * (((1 << (5 * b.y)) - (1 << (5 * a.y))) & 0x108421);
}
int countBits(int v) {
  v = (v & 0x55555555) + ((v >> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >> 2) & 0x33333333);
  v = (v & 0x0f0f0f0f) + ((v >> 4) & 0x0f0f0f0f);
  return (v * 0x01010101) >> 24;
}

// Soft shadows: the share of the light that is not hidden. What the light sees
// of the model is cut into squares, small ones near the point and large ones
// further away. Each square hides those parts of the light that lie behind it
// as seen from the point (Schwarz and Stamminger, "Bitmask soft shadows",
// 2007). So the edges get wider with the distance, and things that hide the
// same part of the light do not count twice. On the table, the lowest parts of
// the model hide the main light too, where higher ones cover them.
float litShare(int i, vec3 p, vec3 normal, float turn, bool isTable) {
  float radius = uShadowSphere[i].w;
  float texel = 2.0 * radius / float(textureSize(uShadows, 0).x);
  vec3 f = p + 1.5 * texel * normal - uShadowSphere[i].xyz;
  vec3 q = vec3(dot(f, uShadowRight[i]), dot(f, uShadowUp[i]), dot(f, uShadowToward[i]));
  float height = radius - q.z;
  if (height <= 0.0) return 1.0;
  vec2 size = 0.92 * uBoxSize[i]; // the light is weak at its edges
  if (any(greaterThan(abs(q.xy) - size * height, vec2(radius)))) return 1.0;
  vec2 shift = fract(turn * vec2(13.7, 31.3));
  int hidden = 0;
  float wide = height;
  int rings = i == 0 ? 4 : 2; // the other lights are weak
  for (int ring = 0; ring < rings; ring += 1) {
    wide /= 3.0;
    for (int k = 0; k < 9; k += 1) {
      if (k == 4 && ring < rings - 1) continue;
      vec2 square_ = wide * vec2(2 * (k % 3) - 2, 2 * (k / 3) - 2);
      vec2 at = square_ + wide * (2.0 * fract(turn * vec2(5.3, 17.9) + float(9 * ring + k) * vec2(0.754878, 0.569840)) - 1.0);
      for (int one = i; one < 4; one += 3) {
        float above = topAt(one, q.xy + at * size, ring < 3 || one == 3, radius) - q.z;
        if (above > 1.5 * texel) hidden |= partsWithin((square_ - wide) / above, (square_ + wide) / above, shift);
        if (!isTable) break;
      }
    }
  }
  return 1.0 - float(countBits(hidden)) / 25.0;
}

#ifdef TINT
uniform sampler2DArray uTints; // what glass keeps from the light of each box
vec3 tintAt(int i, vec3 p, float turn) {
  float radius = uShadowSphere[i].w;
  vec3 f = p - uShadowSphere[i].xyz;
  vec2 at = vec2(dot(f, uShadowRight[i]), dot(f, uShadowUp[i]));
  // It is not known how high the glass is; half of what is above is likely.
  vec2 wide = 0.85 * uBoxSize[i] * max(0.02 * radius, 0.5 * (radius - dot(f, uShadowToward[i])));
  vec3 sum = vec3(0.0);
  for (int k = 0; k < 8; k += 1) {
    vec2 q = (at + spiral(k, 8, turn) * wide) / radius;
    sum += all(lessThan(abs(q), vec2(1.0))) ? exp(-textureLod(uTints, vec3(0.5 + 0.5 * q, i), 0.0).rgb) : vec3(1.0);
  }
  return sum / 8.0;
}
#endif

struct Probe { vec4 open; vec3 color; };
Probe probeAt(int id, vec3 p) {
  Probe probe;
  probe.open = vec4(3.5449, 0.0, 0.0, 0.0);
  probe.color = vec3(0.0);
  if (uProbeWeight == 0.0) return probe;
  vec2 ends = id < uSpheres ? vec2(id) : fetchRow(uPrimitives, 3 * id + 2).xy;
  if (ends.x < 0.0) return probe;
  float share = 0.0;
  if (id >= uSpheres) {
    vec3 a = fetchRow(uPrimitives, 3 * id).xyz;
    vec3 axis = fetchRow(uPrimitives, 3 * id + 1).xyz - a;
    share = clamp(dot(p - a, axis) / dot(axis, axis), 0.0, 1.0);
  }
  probe.open = mix(fetchRow(uOpen, int(ends.x)), fetchRow(uOpen, int(ends.y)), share) * uProbeWeight;
  vec4 closed = mix(fetchRow(uClosed, int(ends.x)), fetchRow(uClosed, int(ends.y)), share);
  probe.color = closed.rgb / max(closed.a, 1e-4);
  return probe;
}

// The light of each box that gets to a point, in the columns. Points inside of
// the model have only some of the glass above them.
mat3 litAt(vec3 p, vec3 normal, vec3 isNeeded, float turn, bool isTable) {
  float weight = shadowWeight(p);
  if (weight == 0.0) return mat3(uBoxColor[0], uBoxColor[1], uBoxColor[2]);
  mat3 lit;
  for (int i = 0; i < 3; i += 1) {
    lit[i] = isNeeded[i] > 0.0 ? litShare(i, p, normal, turn, isTable) * uBoxColor[i] : vec3(0.0);
#ifdef TINT
    if (isNeeded[i] > 0.0) lit[i] *= pow(tintAt(i, p, turn), vec3(isTable ? 1.0 : 0.5));
#endif
    lit[i] = mix(uBoxColor[i], lit[i], weight);
  }
  return lit;
}

// The light from a surface toward v.
vec3 shade(Surface s, Probe probe, vec3 p, vec3 v, vec3 flatNormal, float ao, float turn) {
  vec3 n = s.normal;
  float cosine = clamp(dot(n, v), 0.02, 1.0);
  vec3 r = reflect(-v, n);
  vec3 wn = uStudio * n;
  vec3 wr = uStudio * r;
  vec4 matte = textureLod(uStudioMap, vec3(toSquare(wn), ${MATTE_LAYER}.0), 0.0);
#ifdef INSIDE
  // Some light finds its way from everywhere.
  mat3 lit = mat3(0.22 * uBoxColor[0], 0.7 * uBoxColor[1], 0.4 * uBoxColor[2]);
#else
  mat3 lit = litAt(p, flatNormal, vec3(greaterThan(matte.gba, vec3(1e-4))), turn, false);
#endif

  // The room, as far as it is visible, and light from the parts in its way.
  float open = clamp(0.282095 * probe.open.x + 0.325735 * dot(probe.open.yzw, n), 0.0, 1.0);
  float openThere = clamp(0.282095 * probe.open.x + 0.55 * dot(probe.open.yzw, r), 0.0, 1.0);
  float weight = shadowWeight(p);
  open = mix(1.0, open, weight);
  openThere = mix(1.0, openThere, weight);
  float corner = mix(1.0, ao, 0.65 * weight);
  float around = clamp(0.282095 * probe.open.x, 0.05, 1.0);
  vec3 bounce = probe.color * uMeanLight * around / (1.0 - probe.color * (1.0 - around));
  vec3 fromRoom = mix(bounce, uRoomTint * matte.r, open) * corner;
  vec3 diffuse = fromRoom + lit * matte.gba;

  vec3 shares[2];
  vec3 mirrored[2];
  float roughness = s.roughness;
  vec3 f0 = s.kind == METAL ? s.color : vec3(normalReflectance(s.index));
  for (int k = 0; k < 2; k += 1) {
    vec3 gain;
    shares[k] = layerAlbedo(f0, cosine, roughness, gain);
    vec4 there = studioAt(normalize(mix(wr, wn, square(square(roughness)) * 0.6)), roughness);
    float hidden = mix(corner, sqrt(corner), roughness);
    mirrored[k] = mix(bounce, uRoomTint * there.r, openThere) * hidden
      + lit * there.gba;
    if (s.coat == 0.0) break;
    roughness = s.coatRoughness;
    f0 = vec3(0.04);
  }
  vec3 result = shares[0] * mirrored[0];
  if (s.kind != METAL) result += (1.0 - shares[0]) * s.color * diffuse;
  if (s.coat > 0.0) result = mix(result, mirrored[1], s.coat * shares[1]);
  return result;
}
`;

// What is seen through solid glass: one ray that is bent at every surface, with
// the reflection of the studio where it enters.
const GLANCE = `
uniform bool uHasTable;
int glance(inout vec3 o, inout vec3 d, inout vec3 normal, inout vec3 weight, inout vec3 light) {
  int own = -1;
  bool isInside = false;
  int depth = 0;
  vec3 tint = vec3(1.0);
  for (int event = 0; event < 12; event += 1) {
    Hit hit;
    bool isMet = trace(o, d, own, isInside, hit);
    float slope = dot(uTable.xyz, d);
    float down = uHasTable && depth == 0 && slope < -1e-5 ? (uTable.w - dot(uTable.xyz, o)) / slope : -1.0;
    if (down > 0.0 && (!isMet || down < hit.t)) {
      o += down * d;
      normal = uTable.xyz;
      return -2;
    }
    if (!isMet) return -1;
    vec3 p = o + hit.t * d;
    if (depth > 0) weight *= pow(tint, vec3(hit.t));
    o = p;
    own = hit.id;
    if (hit.id < uFirstFace && int(fetchRow(uPalette, 2 * (int(fetchRow(uPrimitives, 3 * hit.id + 1).w) & 1023)).w) != GLASS) {
      normal = hit.normal;
      return hit.id;
    }
    Surface s = traceSurface(hit, p);
    if (s.kind == THIN) {
      float share = thinGlass(-dot(d, hit.normal), s.index);
      light += weight * share * studioLight(uStudio * reflect(d, hit.normal));
      weight *= (1.0 - share) * s.color;
      isInside = false;
    } else if (!hit.isExit) {
      isInside = true;
      if (depth == 0) {
        float share = fresnelGlass(-dot(d, hit.normal), s.index);
        light += weight * share * studioLight(uStudio * reflect(d, hit.normal));
        weight *= 1.0 - share;
        d = refract(d, hit.normal, 1.0 / s.index);
      }
      depth += 1;
      tint = pow(s.color, vec3(0.5 / fetchRow(uPrimitives, 3 * hit.id).w));
    } else {
      isInside = false;
      depth -= 1;
      if (depth == 0) {
        float share = fresnelGlass(dot(d, hit.normal), 1.0 / s.index);
        if (share >= 1.0) {
          d = reflect(d, hit.normal);
          depth = 1;
          isInside = true;
        } else {
          // What is reflected here leaves elsewhere, about as bright.
          d = refract(d, -hit.normal, s.index);
        }
      }
    }
  }
  return -1;
}
`;

export const LIGHT = `${HEAD}${CAMERA}${PRIMITIVES}${SURFACES}${STUDIO}${NORMALS}${LIGHTING}
uniform usampler2D uGeometry;
uniform sampler2D uOcclusion;
uniform vec2 uSize;
uniform vec4 uTable;
uniform vec3 uPaint, uModelColor;
uniform float uTableRoughness, uTableIndex;
uniform sampler2D uTableShade;
uniform float uTableReach;
uniform vec3 uShadePlace;
uniform vec3 uTablePlace; // below the middle of the model
uniform bool uIsTransparent;
#ifdef INSIDE
uniform float uHaze, uLamp;

// What a small lamp beside the camera adds.
vec3 lampLight(Surface s, vec3 p, vec3 v) {
  vec3 l = uEye - 1.2 * uRight + 1.6 * uUp - p;
  float away = dot(l, l);
  l = normalize(l);
  float nl = max(0.0, dot(s.normal, l));
  float nv = clamp(dot(s.normal, v), 0.02, 1.0);
  vec3 h = normalize(l + v);
  float nh = clamp(dot(s.normal, h), 0.0, 1.0);
  float alpha = square(max(s.roughness, 0.15));
  vec3 f0 = s.kind == METAL ? s.color : vec3(normalReflectance(s.index));
  vec3 sum = lobe(alpha, nh) * visibility(alpha, nl, nv) * fresnel(f0, dot(v, h));
  if (s.kind != METAL) sum += s.color / PI;
  return uLamp * PI * sum * nl / (1.0 + away / 60.0);
}
#endif
#ifdef MIRROR
uniform sampler2D uMirror; // the model as the table reflects it
uniform usampler2D uMirrorGeometry;
#endif
#ifdef GLASS_SEEN
${FACES}${GLASSES}${TRACE}${GLANCE}
#endif
out vec4 result;

float occlusionAt(vec2 place, float t) {
  vec2 size = vec2(textureSize(uOcclusion, 0));
  vec2 at = place * size - 0.5;
  ivec2 corner = ivec2(floor(at));
  vec2 f = at - vec2(corner);
  vec2 sum = vec2(0.0);
  for (int i = 0; i < 4; i += 1) {
    ivec2 step = ivec2(i & 1, i >> 1);
    ivec2 pixel = clamp(corner + step, ivec2(0), ivec2(size) - 1);
    float there = uintBitsToFloat(texelFetch(uGeometry, 2 * pixel, 0).y);
    float weight = mix(1.0 - f.x, f.x, float(step.x)) * mix(1.0 - f.y, f.y, float(step.y));
    weight *= max(1e-3, 1.0 - abs(there - t) / (0.01 * t));
    sum += weight * vec2(texelFetch(uOcclusion, pixel, 0).r, 1.0);
  }
  return sum.y > 0.0 ? sum.x / sum.y : 1.0;
}

#ifdef MIRROR
// Where the picture shows a point.
vec2 placeOf(vec3 p) {
  p -= uEye;
  return 0.5 + 0.5 * (vec2(dot(p, uRight), dot(p, uUp)) / (-dot(p, uBack) * uTan) + uShift);
}
#endif

// The light from a point of the table, which passes over into the backdrop far
// away from the model.
vec3 tableLight(vec3 p, vec3 d, vec2 place, float t, float ao, float turn, vec3 behind) {
  vec3 n = uTable.xyz;
  vec3 f = p - uTablePlace;
  float fade = smoothstep(5.0 * uTableRadius, 14.0 * uTableRadius, length(f));
  if (fade >= 1.0) return behind;
  vec4 matte = textureLod(uStudioMap, vec3(toSquare(vec3(0, 1, 0)), ${MATTE_LAYER}.0), 0.0);
  vec3 inStudio = uStudio * (p - uShadePlace);
  float shaded = textureLod(uTableShade, 0.5 + 0.5 * inStudio.xz / uTableReach, 0.0).r
    * (1.0 - smoothstep(0.7, 1.0, max(abs(inStudio.x), abs(inStudio.z)) / uTableReach));
  float open = mix(1.0, (1.0 - shaded) * ao, shadowWeight(p));
  mat3 lit = litAt(p, n, vec3(1.0), turn, true);
  vec3 color = uPaint * (mix(0.6 * uModelColor * uMeanLight, uRoomTint * matte.r, open) + lit * matte.gba);
  if (uTableIndex > 1.0) {
    vec3 gain;
    float steep = clamp(dot(n, -d), 0.02, 1.0);
    vec3 share = layerAlbedo(vec3(normalReflectance(uTableIndex)), steep, uTableRoughness, gain);
    vec3 ahead = uStudio * reflect(d, n);
    vec4 there = textureLod(uStudioMap, vec3(0.5 + atan(ahead.x, -ahead.z) / (2.0 * PI), ahead.y, ${TABLE_LAYER}), 0.0);
#ifdef MIRROR
    // The mirrored model, met by rays that spread as in path tracing. They go
    // to a guessed distance first, then to the right one. How much of the room
    // and of each box they miss is a ratio of two sums, which has less noise
    // than the light itself (Heitz et al., "Combining analytic direct
    // illumination and stochastic shadows", 2018).
    float away = 0.0;
    float found = 0.0;
    float wide = 1.4 * square(uTableRoughness);
    for (int k = 0; k < 10; k += 1) {
      vec2 at = place + spiral(k, 10, turn) * wide * 0.5 * uRadius / (2.0 * t * uTan);
      uvec4 other = texelFetch(uMirrorGeometry, ivec2(at * vec2(textureSize(uMirrorGeometry, 0))), 0);
      if (other.z != 0u) { away += max(0.0, uintBitsToFloat(other.y) - t); found += 1.0; }
    }
    away = found > 0.0 ? away / found : 0.5 * uRadius;
    vec3 v = vec3(sqrt(1.0 - steep * steep), 0.0, steep);
    vec3 along = normalize(-d - steep * n);
    vec3 aside = cross(n, along);
    vec4 model = vec4(0.0);
    vec3 boxes = vec3(0.0);
    vec3 free = vec3(0.0);
    float sum = 0.0;
    for (int k = 0; k < 16; k += 1) {
      // More of the rays that go far to the side, where the boxes are.
      float rest = 1.0 - (float(k) + turn) / 16.0;
      vec3 h = visibleMirror(v, square(uTableRoughness), vec2(fract(0.618034 * float(k) + turn), 1.0 - rest * rest));
      vec3 l = reflect(-v, h);
      if (l.z <= 0.0) continue;
      vec3 level = l.x * along + l.y * aside;
      vec2 at = placeOf(p + away * (level - l.z * n));
      uvec4 other = texelFetch(uMirrorGeometry, ivec2(at * vec2(textureSize(uMirrorGeometry, 0))), 0);
      if (other.z != 0u) at = placeOf(p + max(0.0, uintBitsToFloat(other.y) - t) * (level - l.z * n));
      vec4 seen = textureLod(uMirror, at, 0.0);
      vec3 w = uStudio * (level + l.z * n);
      float part = rest * fresnel(vec3(normalReflectance(uTableIndex)), dot(v, h)).g;
      vec3 light = part * vec3(boxAt(0, w), boxAt(1, w), boxAt(2, w));
      model += part * seen;
      sum += part;
      boxes += light;
      free += light * (1.0 - seen.a);
    }
    model /= max(sum, 1e-4);
    vec3 mirrored = model.rgb + uRoomTint * there.r * (1.0 - model.a);
    for (int i = 0; i < 3; i += 1) mirrored += there[i + 1] * (boxes[i] > 1e-4 ? uBoxColor[i] * free[i] / boxes[i] : lit[i]);
    vec3 unobstructed = uRoomTint * there.r + mat3(uBoxColor[0], uBoxColor[1], uBoxColor[2]) * there.gba;
    mirrored = mix(unobstructed, mirrored, shadowWeight(p));
#else
    vec3 mirrored = uRoomTint * there.r + lit * there.gba;
#endif
    color = color * (1.0 - share) + share * mirrored;
  }
  return mix(color, behind, fade);
}

void main() {
  vec2 place = gl_FragCoord.xy / uSize;
  uvec4 here = texelFetch(uGeometry, ivec2(gl_FragCoord.xy), 0);
  vec3 o, d;
  cameraRay(place, o, d);
  vec3 behind = uIsTransparent ? vec3(0.0) : backdrop(uStudio * d, place);
  result = vec4(behind, uIsTransparent ? 0.0 : 1.0);
  if (here.z == 0u) return;
  float t = uintBitsToFloat(here.y);
  vec3 p = o + t * d;
  float turn = spread(gl_FragCoord.xy, uFrame);
  float ao = occlusionAt(place, t);
  result.a = 1.0;
  int id = here.z == TABLE ? -2 : int(here.z) - 1;
  vec3 normal = unpackNormal(here.x);
  vec3 weight = vec3(1.0);
  vec3 light = vec3(0.0);
#ifdef GLASS_SEEN
  if (id >= 0 && int(fetchRow(uPalette, 2 * (int(fetchRow(uPrimitives, 3 * id + 1).w) & 1023)).w) == GLASS) {
    id = glance(o, d, normal, weight, light);
    p = o;
    ao = 1.0;
    behind = studioLight(uStudio * d);
  }
#endif
  if (id == -1) light += weight * behind;
  else if (id == -2) light += weight * tableLight(p, d, place, t, ao, turn, behind);
  else {
    Surface s = surfaceOf(id, p, normal);
#ifdef INSIDE
    light += weight * (shade(s, Probe(vec4(2.6, 0.0, 0.0, 0.0), 0.5 * uModelColor), p, -d, normal, ao, turn) + lampLight(s, p, -d) * ao);
    light = mix(behind, light, exp(-square(t * uHaze)));
#else
    light += weight * shade(s, probeAt(id, p), p, -d, normal, ao, turn);
#endif
  }
  result.rgb = light;
}`;
