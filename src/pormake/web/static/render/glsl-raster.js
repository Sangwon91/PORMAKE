// Shaders for the picture while something moves. Every primitive is a small
// box or square whose pixels are intersected exactly. The first pass only
// notes which primitive a pixel shows; everything else follows from that.

import {
  CAMERA, HEAD, MATERIALS, OCTAHEDRON, PRIMITIVES, RANDOM, STUDIO, SURFACES,
} from "./glsl-common.js";

export const PRIMITIVE_VERTEX = `${HEAD}${PRIMITIVES}
uniform sampler2D uPalette;
uniform mat4 uProjection;
uniform vec3 uEye, uBack;
uniform bool uParallel;
uniform int uFirst;    // of the primitives that are drawn
uniform bool uIsGlass; // draws only what is of glass, or only what is not
flat out int vId;
void main() {
  int id = uFirst + gl_InstanceID;
  vId = id;
  vec4 a = fetchRow(uPrimitives, 3 * id);
  vec4 b = fetchRow(uPrimitives, 3 * id + 1);
  bool isGlass = fetchRow(uPalette, 2 * (int(b.w) & 1023)).w > 1.5;
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  if (isGlass != uIsGlass) return;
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
uniform vec2 uSize;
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
  cameraRay(gl_FragCoord.xy / uSize, o, d);
  if (!meetPrimitive(vId, o, d, t, normal)) discard;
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

// The studio as rough surfaces reflect it, for every direction, and in the
// last layer what arrives on a matte one. The room is in the red channel, one
// box in each of the others, because their shadows are different.
export const STUDIO_LAYERS = 8;
export const STUDIO_MAP = `${HEAD}${STUDIO}${OCTAHEDRON}
uniform int uLayer;
uniform vec2 uSize;
out vec4 result;
const int SAMPLES = 256;
void main() {
  vec3 n = fromSquare(gl_FragCoord.xy / uSize);
  vec3 right = normalize(abs(n.y) < 0.9 ? cross(vec3(0, 1, 0), n) : cross(vec3(1, 0, 0), n));
  vec3 up = cross(n, right);
  bool isMatte = uLayer == ${STUDIO_LAYERS - 1};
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
    if (texture(uDepth, q.xy).r >= q.z) seen += 0.25;
    else color += 0.25 * vec4(toLight(texture(uColors, q.xy).rgb), 1.0);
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

const LIGHTING = `${MATERIALS}${OCTAHEDRON}${RANDOM}
uniform sampler2DArray uStudioMap;
uniform sampler2DArray uShadows;
uniform vec3 uShadowRight[3], uShadowUp[3], uShadowToward[3]; // in the model
uniform vec3 uCenter;   // of the model
uniform float uRadius;
uniform sampler2D uOpen, uClosed; // of the probes
uniform float uProbeWeight;
uniform vec3 uRoomTint, uMeanLight;
uniform int uFrame;

vec4 studioAt(vec3 w, float roughness) {
  float layer = clamp((roughness - 0.1) / 0.15, 0.0, 6.0);
  vec2 at = toSquare(w);
  vec4 soft = mix(texture(uStudioMap, vec3(at, floor(layer))), texture(uStudioMap, vec3(at, min(6.0, floor(layer) + 1.0))),
    fract(layer));
  if (roughness >= 0.1) return soft;
  vec4 sharp = vec4(brightness(room(w)), boxAt(0, w), boxAt(1, w), boxAt(2, w));
  return mix(sharp, soft, smoothstep(0.04, 0.1, roughness));
}

const int LOOKS = 12;
const int TAPS = 14;

// Soft shadows: first the mean height of what is between a point and the
// light, which gives the width of the shadow's edge, then the share of the
// light that is covered (Fernando, "Percentage-closer soft shadows", 2005).
// Only what lies within the cone of light rays counts in both steps.
// Height of the model above a place, as seen from the light; far below where
// there is nothing.
float topAt(int i, vec2 place) {
  float depth = textureLod(uShadows, vec3(0.5 + 0.5 * place / uRadius, i), 0.0).r;
  return depth < 1.0 && all(lessThan(abs(place), vec2(uRadius))) ? uRadius * (1.0 - 2.0 * depth) : -1e6;
}
float litShare(int i, vec3 p, vec3 normal, float turn) {
  float texel = 2.0 * uRadius / float(textureSize(uShadows, 0).x);
  vec3 f = p + 1.5 * texel * normal - uCenter;
  vec3 q = vec3(dot(f, uShadowRight[i]), dot(f, uShadowUp[i]), dot(f, uShadowToward[i]));
  float height = uRadius - q.z;
  if (height <= 0.0) return 1.0;
  float bias = 1.5 * texel;
  vec2 reach = 0.85 * uBoxSize[i] * height;
  if (any(greaterThan(abs(q.xy) - reach, vec2(uRadius)))) return 1.0;
  float sum = 0.0;
  float count = 0.0;
  for (int k = 0; k < LOOKS; k += 1) {
    vec2 at = spiral(k, LOOKS, turn);
    float above = topAt(i, q.xy + at * reach) - q.z;
    if (above > max(bias, 0.7 * length(at) * height)) { sum += above; count += 1.0; }
  }
  // What is close is easily missed by a wide search.
  float straight = topAt(i, q.xy) - q.z;
  if (straight > bias && straight < 1.5) { sum += straight; count += 1.0; }
  // Finding nothing does not mean that there is nothing.
  float mean = count > 0.0 ? sum / count : 0.4 * height;
  vec2 wide = max(0.85 * uBoxSize[i] * mean, vec2(0.75 * texel));
  float lit = 0.0;
  for (int k = 0; k < TAPS; k += 1) {
    vec2 at = spiral(k, TAPS, turn + 0.37);
    lit += topAt(i, q.xy + at * wide) - q.z > max(bias, 0.35 * length(at) * mean) ? 0.0 : 1.0;
  }
  return lit / float(TAPS);
}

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

// The light from a surface toward v.
vec3 shade(Surface s, Probe probe, vec3 p, vec3 v, vec3 flatNormal, float ao, float turn) {
  vec3 n = s.normal;
  float cosine = clamp(dot(n, v), 0.02, 1.0);
  vec3 r = reflect(-v, n);
  vec3 wn = uStudio * n;
  vec3 wr = uStudio * r;
  vec4 matte = texture(uStudioMap, vec3(toSquare(wn), ${STUDIO_LAYERS - 1}.0));
  vec3 lit;
  for (int i = 0; i < 3; i += 1) lit[i] = matte[i + 1] > 1e-4 ? litShare(i, p, flatNormal, turn) : 0.0;

  // The room, as far as it is visible, and light from the parts in its way.
  float open = clamp(0.282095 * probe.open.x + 0.325735 * dot(probe.open.yzw, n), 0.0, 1.0);
  float openThere = clamp(0.282095 * probe.open.x + 0.55 * dot(probe.open.yzw, r), 0.0, 1.0);
  float corner = mix(ao, 1.0, 0.35);
  float around = clamp(0.282095 * probe.open.x, 0.05, 1.0);
  vec3 bounce = probe.color * uMeanLight * around / (1.0 - probe.color * (1.0 - around));
  vec3 fromRoom = mix(bounce, uRoomTint * matte.r, open) * corner;
  vec3 diffuse = fromRoom + lit.x * matte.g * uBoxColor[0] + lit.y * matte.b * uBoxColor[1] + lit.z * matte.a * uBoxColor[2];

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
      + lit.x * there.g * uBoxColor[0] + lit.y * there.b * uBoxColor[1] + lit.z * there.a * uBoxColor[2];
    if (s.coat == 0.0) break;
    roughness = s.coatRoughness;
    f0 = vec3(0.04);
  }
  vec3 result = shares[0] * mirrored[0];
  if (s.kind == PLASTIC) result += (1.0 - shares[0]) * s.color * diffuse;
  if (s.coat > 0.0) result = mix(result, mirrored[1], s.coat * shares[1]);
  return result;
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
uniform vec3 uTablePlace; // below the middle of the model
uniform bool uIsTransparent;
#ifdef MIRROR
uniform sampler2D uMirror; // the model as the table reflects it
uniform usampler2D uMirrorGeometry;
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
  if (here.z != TABLE) {
    int id = int(here.z) - 1;
    vec3 flatNormal = unpackNormal(here.x);
    Surface s = surfaceOf(id, p, flatNormal);
    result = vec4(shade(s, probeAt(id, p), p, -d, flatNormal, ao, turn), 1.0);
    return;
  }
  // The table.
  vec3 n = uTable.xyz;
  vec3 f = p - uTablePlace;
  float away = length(f);
  float fade = smoothstep(5.0 * uRadius, 14.0 * uRadius, away);
  if (fade >= 1.0) return;
  vec4 matte = texture(uStudioMap, vec3(toSquare(vec3(0, 1, 0)), ${STUDIO_LAYERS - 1}.0));
  vec3 lit;
  for (int i = 0; i < 3; i += 1) lit[i] = litShare(i, p, n, turn);
  vec3 inStudio = uStudio * f;
  float shaded = texture(uTableShade, 0.5 + 0.5 * inStudio.xz / uTableReach).r
    * (1.0 - smoothstep(0.7, 1.0, max(abs(inStudio.x), abs(inStudio.z)) / uTableReach));
  float open = (1.0 - shaded) * ao;
  vec3 light = mix(0.6 * uModelColor * uMeanLight, uRoomTint * matte.r, open) + lit.x * matte.g * uBoxColor[0] + lit.y * matte.b * uBoxColor[1]
    + lit.z * matte.a * uBoxColor[2];
  vec3 color = uPaint * light;
  if (uTableIndex > 1.0) {
    vec3 gain;
    vec3 share = layerAlbedo(vec3(normalReflectance(uTableIndex)), clamp(dot(n, -d), 0.02, 1.0), uTableRoughness, gain);
    vec3 r = reflect(d, n);
    vec4 there = studioAt(uStudio * r, uTableRoughness);
    vec3 mirrored = uRoomTint * there.r + there.g * uBoxColor[0] + there.b * uBoxColor[1] + there.a * uBoxColor[2];
#ifdef MIRROR
    // The mirrored model, less sharp the further it is from the table.
    float away = 0.0;
    float found = 0.0;
    float wide = 1.4 * square(uTableRoughness);
    for (int k = 0; k < 10; k += 1) {
      vec2 at = place + spiral(k, 10, turn) * wide * 0.5 * uRadius / (2.0 * t * uTan);
      uvec4 other = texelFetch(uMirrorGeometry, ivec2(at * vec2(textureSize(uMirrorGeometry, 0))), 0);
      if (other.z != 0u) { away += max(0.0, uintBitsToFloat(other.y) - t); found += 1.0; }
    }
    away = found > 0.0 ? away / found : 0.5 * uRadius;
    vec4 sum = vec4(0.0);
    for (int k = 0; k < 16; k += 1) sum += texture(uMirror, place + spiral(k, 16, turn) * wide * away / (2.0 * t * uTan));
    mirrored = mirrored * (1.0 - sum.a / 16.0) + sum.rgb / 16.0;
#endif
    color = color * (1.0 - share) + share * mirrored;
  }
  result.rgb = mix(color, behind, fade);
}`;
