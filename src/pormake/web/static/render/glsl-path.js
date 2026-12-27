// Path tracing: light is followed backwards from the camera through the scene,
// with every reflection and refraction on its way (Kajiya, "The rendering
// equation", 1986). One run adds one sample to every pixel of a tile.

import { CAMERA, FACES, GLASSES, HEAD, MATERIALS, PRIMITIVES, STUDIO, SURFACES } from "./glsl-common.js";

// Numbers that are even in all of their digits and differ from pixel to pixel
// (Burley, "Practical hash-based Owen scrambling", JCGT 2020).
const SAMPLES = `
uint gIndex, gPixel, gDimension;
uint reverseBits(uint x) {
  x = (x >> 16) | (x << 16);
  x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
  x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
  x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
  return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
}
// Shuffles from the highest bit down; takes and gives reversed bits.
uint shuffleBits(uint x, uint seed) {
  x += seed;
  x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u;
  return x;
}
vec2 next2() {
  gDimension += 1u;
  uint seed = scramble(gPixel ^ (gDimension * 0x9e3779b9u));
  uint i = reverseBits(shuffleBits(reverseBits(gIndex), seed));
  uint x = i;
  i ^= (i >> 1) & 0x55555555u; i ^= (i >> 2) & 0x33333333u; i ^= (i >> 4) & 0x0f0f0f0fu;
  i ^= (i >> 8) & 0x00ff00ffu; i ^= i >> 16;
  uvec2 both = uvec2(reverseBits(shuffleBits(x, scramble(seed + 1u))), reverseBits(shuffleBits(i, scramble(seed + 2u))));
  return min(vec2(both) * 2.3283064365386963e-10, vec2(0.99999994));
}
`;

// Finding what a ray meets, in the tree of bvh.js.
export const TRACE = `
uniform sampler2D uNodes, uSolids;
uniform int uFirstFace; // number of the first triangle, after all primitives
struct Hit { float t; int id; vec3 normal; bool isExit; };

// The parts of a node that a ray meets before \`far\`, by their distance.
vec2 openNode(int node, vec3 o, vec3 inverse, float far, out ivec2 inside) {
  vec4 a = fetchRow(uNodes, 4 * node);
  vec4 b = fetchRow(uNodes, 4 * node + 1);
  vec3 c = fetchRow(uNodes, 4 * node + 2).xyz;
  vec3 d = fetchRow(uNodes, 4 * node + 3).xyz;
  inside = ivec2(a.w, b.w);
  vec3 p = (a.xyz - o) * inverse;
  vec3 q = (b.xyz - o) * inverse;
  vec3 near = min(p, q);
  vec3 last = max(p, q);
  vec3 r = (c - o) * inverse;
  vec3 s = (d - o) * inverse;
  vec3 near2 = min(r, s);
  vec3 last2 = max(r, s);
  vec2 enter = vec2(max(largest(near), 0.0), max(largest(near2), 0.0));
  vec2 leave = vec2(min(last.x, min(last.y, last.z)), min(last2.x, min(last2.y, last2.z)));
  return vec2(enter.x <= min(leave.x, far) ? enter.x : 1e30, enter.y <= min(leave.y, far) ? enter.y : 1e30);
}
vec3 invert(vec3 d) {
  return 1.0 / vec3(abs(d.x) < 1e-9 ? 1e-9 : d.x, abs(d.y) < 1e-9 ? 1e-9 : d.y, abs(d.z) < 1e-9 ? 1e-9 : d.z);
}

// A triangle (Moeller and Trumbore, "Fast, minimum storage ray/triangle
// intersection", 1997).
bool meetFace(int face, vec3 o, vec3 d, out vec2 t) {
  vec3 a = fetchRow(uFaces, 4 * face).xyz;
  vec3 e = fetchRow(uFaces, 4 * face + 1).xyz - a;
  vec3 f = fetchRow(uFaces, 4 * face + 2).xyz - a;
  vec3 h = cross(d, f);
  float volume = dot(e, h);
  if (abs(volume) < 1e-12) return false;
  vec3 s = (o - a) / volume;
  float u = dot(s, h);
  vec3 q = cross(s, e);
  float v = dot(d, q);
  t = vec2(dot(f, q));
  return u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t.x > 1e-4;
}
// Its normal at a point, against the direction d.
vec3 faceNormal(int face, vec3 p, vec3 d) {
  vec4 a = fetchRow(uFaces, 4 * face);
  vec4 b = fetchRow(uFaces, 4 * face + 1);
  vec4 c = fetchRow(uFaces, 4 * face + 2);
  vec3 flat_ = cross(b.xyz - a.xyz, c.xyz - a.xyz);
  float whole = dot(flat_, flat_);
  float v = dot(cross(b.xyz - a.xyz, p - a.xyz), flat_) / whole;
  float u = dot(cross(p - a.xyz, c.xyz - a.xyz), flat_) / whole;
  vec3 n = normalize(cornerNormal(a.w) * (1.0 - u - v) + cornerNormal(b.w) * u + cornerNormal(c.w) * v);
  return dot(n, d) > 0.0 ? -n : n;
}

// The solid with the given place in the tree. \`own\` is the one that the ray
// starts on; it can only be left, and only if the ray starts into it.
bool meetSolid(int place, vec3 o, vec3 d, int own, bool isInside, out vec2 t, out bvec2 ends, out vec4 a, out vec4 b,
  out bool isClear) {
  a = fetchRow(uSolids, 2 * place);
  b = fetchRow(uSolids, 2 * place + 1);
  int code = int(b.w);
  isClear = (code & 2) != 0;
  bool isOwn = code >> 3 == own;
  if (isOwn && !isInside) return false;
  ends = bvec2(false);
  if ((code & 4) != 0) return meetFace((code >> 3) - uFirstFace, o, d, t);
  if (!((code & 1) == 0 ? meetSphere(o, d, a.xyz, a.w, t) : meetCylinder(o, d, a.xyz, b.xyz, a.w, t, ends))) return false;
  if (isOwn) t.x = -1.0;
  return t.x > 0.0 || (isClear && t.y > 1e-4);
}

bool trace(vec3 o, vec3 d, int own, bool isInside, out Hit hit) {
  vec3 inverse = invert(d);
  int stack[40];
  int top = 0;
  int node = 0;
  hit.t = 1e30;
  hit.id = -1;
  int best = -1;
  bvec2 bestEnds;
  vec4 a, b;
  for (int guard = 0; guard < 4096; guard += 1) {
    if (node <= 0 && guard > 0) {
      int first = -node >> 3;
      int last = first + (-node & 7);
      for (int i = first; i < last; i += 1) {
        vec2 t;
        bvec2 ends;
        bool isClear;
        if (!meetSolid(i, o, d, own, isInside, t, ends, a, b, isClear)) continue;
        bool isExit = t.x <= 0.0;
        float at = isExit ? t.y : t.x;
        if (at < hit.t) { hit.t = at; hit.isExit = isExit; best = i; bestEnds = ends; }
      }
      if (top == 0) break;
      top -= 1;
      node = stack[top];
      continue;
    }
    ivec2 inside;
    vec2 at = openNode(node, o, inverse, hit.t, inside);
    bvec2 isMet = lessThan(at, vec2(1e29));
    if (isMet.x && isMet.y) {
      bool isFirstNear = at.x <= at.y;
      node = isFirstNear ? inside.x : inside.y;
      stack[top] = isFirstNear ? inside.y : inside.x;
      top += 1;
    } else if (isMet.x || isMet.y) {
      node = isMet.x ? inside.x : inside.y;
    } else {
      if (top == 0) break;
      top -= 1;
      node = stack[top];
    }
  }
  if (best < 0) return false;
  a = fetchRow(uSolids, 2 * best);
  b = fetchRow(uSolids, 2 * best + 1);
  hit.id = int(b.w) >> 3;
  vec3 p = o + hit.t * d;
  if (hit.id >= uFirstFace) {
    hit.isExit = false;
    hit.normal = faceNormal(hit.id - uFirstFace, p, d);
    return true;
  }
  hit.normal = (int(b.w) & 1) == 0 ? (p - a.xyz) / a.w
    : cylinderNormal(p, d, a.xyz, b.xyz, hit.isExit ? bestEnds.y : bestEnds.x, hit.isExit);
  return true;
}

// The share of light that gets through along a ray. Thin glass lets most of
// it pass; solid glass bends it, so it counts as an obstacle here.
vec3 passing(vec3 o, vec3 d, int own) {
  vec3 inverse = invert(d);
  int stack[40];
  int top = 0;
  int node = 0;
  vec3 share = vec3(1.0);
  for (int guard = 0; guard < 4096; guard += 1) {
    if (node <= 0 && guard > 0) {
      int first = -node >> 3;
      int last = first + (-node & 7);
      for (int i = first; i < last; i += 1) {
        vec2 t;
        bvec2 ends;
        vec4 a, b;
        bool isClear;
        if (!meetSolid(i, o, d, own, false, t, ends, a, b, isClear)) continue;
        int id = int(b.w) >> 3;
        if (id < uFirstFace) {
          if (t.x <= 0.0) continue; // starts in the bore for a bond
          return vec3(0.0);
        }
        int look = 2 * int(fetchRow(uFaces, 4 * (id - uFirstFace) + 3).x);
        float cosine = abs(dot(faceNormal(id - uFirstFace, o + t.x * d, d), d));
        share *= fetchRow(uPalette, look).rgb * (1.0 - thinGlass(cosine, fetchRow(uPalette, look + 1).w));
      }
      if (top == 0) break;
      top -= 1;
      node = stack[top];
      continue;
    }
    ivec2 inside;
    vec2 at = openNode(node, o, inverse, 1e29, inside);
    bvec2 isMet = lessThan(at, vec2(1e29));
    if (isMet.x) {
      node = inside.x;
      if (isMet.y) { stack[top] = inside.y; top += 1; }
    } else if (isMet.y) {
      node = inside.y;
    } else {
      if (top == 0) break;
      top -= 1;
      node = stack[top];
    }
  }
  return share;
}

Surface traceSurface(Hit hit, vec3 p) {
  if (hit.id < uFirstFace) return surfaceOf(hit.id, p, hit.normal);
  Surface s;
  s.normal = hit.normal;
  readLook(int(fetchRow(uFaces, 4 * (hit.id - uFirstFace) + 3).x), s);
  return s;
}
`;

const PATHS = `
uniform vec3 uPaint;
uniform float uTableRoughness, uTableIndex;
uniform bool uHasTable, uIsTransparent;
uniform vec4 uTable;
uniform vec3 uTablePlace;
uniform float uAperture, uFocus;
uniform float uBoxChance[3];

// The density with which \`sampleBoxes\` finds a direction.
float boxDensity(vec3 w) {
  float sum = 0.0;
  for (int i = 0; i < 3; i += 1) {
    float z = dot(w, uBoxDirection[i]);
    if (z <= 0.0) continue;
    vec2 at = vec2(dot(w, uBoxRight[i]), dot(w, uBoxUp[i])) / (z * uBoxSize[i]);
    if (max(abs(at.x), abs(at.y)) < 1.0) sum += uBoxChance[i] / (4.0 * uBoxSize[i].x * uBoxSize[i].y * z * z * z);
  }
  return sum;
}
vec3 sampleBoxes(vec2 u) {
  int i = 0;
  float x = u.x;
  while (i < 2 && x >= uBoxChance[i]) { x -= uBoxChance[i]; i += 1; }
  vec2 at = (2.0 * vec2(min(x / uBoxChance[i], 0.999999), u.y) - 1.0) * uBoxSize[i];
  return normalize(uBoxDirection[i] + at.x * uBoxRight[i] + at.y * uBoxUp[i]);
}

struct Layers { vec3 f0, share, gain; float coat, coatGain, pCoat, pMirror; };
Layers layersOf(Surface s, vec3 v) {
  Layers y;
  float cosine = clamp(dot(s.normal, v), 0.02, 1.0);
  y.f0 = s.kind == METAL ? s.color : vec3(normalReflectance(s.index));
  y.share = layerAlbedo(y.f0, cosine, s.roughness, y.gain);
  y.coat = 0.0;
  vec3 gain = vec3(1.0);
  if (s.coat > 0.0) y.coat = s.coat * layerAlbedo(vec3(0.04), cosine, s.coatRoughness, gain).g;
  y.coatGain = gain.g;
  // Where to look next, about in proportion to what comes from there. The coat
  // reflects little, but it is what shows the lamps, and they are bright.
  float body = s.kind == METAL ? 0.0 : brightness((1.0 - y.share) * s.color);
  float mirror = brightness(y.share);
  y.pCoat = y.coat > 0.0 ? max(0.25, y.coat) : 0.0;
  y.pMirror = (1.0 - y.pCoat) * (s.kind == METAL ? 1.0 : max(0.15, mirror / (mirror + body + 1e-4)));
  return y;
}

// The share of light from l that goes on to v, times the cosine, and the
// density with which \`sampleSurface\` finds l.
vec3 reflectance(Surface s, Layers y, vec3 v, vec3 l, out float density) {
  density = 0.0;
  float nl = dot(s.normal, l);
  if (nl <= 0.0) return vec3(0.0);
  float nv = clamp(dot(s.normal, v), 0.02, 1.0);
  vec3 h = normalize(v + l);
  float nh = clamp(dot(s.normal, h), 0.0, 1.0);
  float vh = clamp(dot(v, h), 0.0, 1.0);
  float alpha = max(1e-3, square(s.roughness));
  float d = lobe(alpha, nh);
  vec3 sum = d * visibility(alpha, nl, nv) * fresnel(y.f0, vh) * y.gain;
  density = y.pMirror * d * 0.5 / (nv + sqrt(alpha * alpha + (1.0 - alpha * alpha) * nv * nv));
  if (s.kind != METAL) {
    sum += (1.0 - y.share) * s.color / PI;
    density += (1.0 - y.pCoat - y.pMirror) * nl / PI;
  }
  sum *= 1.0 - y.coat;
  if (y.pCoat > 0.0) {
    alpha = max(1e-3, square(s.coatRoughness));
    d = lobe(alpha, nh);
    sum += s.coat * d * visibility(alpha, nl, nv) * fresnel(vec3(0.04), vh) * y.coatGain;
    density += y.pCoat * d * 0.5 / (nv + sqrt(alpha * alpha + (1.0 - alpha * alpha) * nv * nv));
  }
  return sum * nl;
}

void frameOf(vec3 n, out vec3 x, out vec3 y) {
  float sign_ = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (sign_ + n.z);
  float b = n.x * n.y * a;
  x = vec3(1.0 + sign_ * n.x * n.x * a, sign_ * b, -sign_ * n.x);
  y = vec3(b, sign_ + n.y * n.y * a, -n.y);
}

// Visible mirrors, or directions in proportion to the cosine.
vec3 sampleSurface(Surface s, Layers y, vec3 v, vec2 u, float choice) {
  vec3 x, z;
  frameOf(s.normal, x, z);
  float angle = 2.0 * PI * u.x;
  if (choice >= y.pCoat + y.pMirror) {
    float r = sqrt(u.y);
    return normalize(r * cos(angle) * x + r * sin(angle) * z + sqrt(max(0.0, 1.0 - u.y)) * s.normal);
  }
  float alpha = max(1e-3, square(choice < y.pCoat ? s.coatRoughness : s.roughness));
  vec3 local = normalize(vec3(dot(v, x), dot(v, z), max(0.02, dot(v, s.normal))));
  vec3 l = reflect(-local, visibleMirror(local, alpha, u));
  return normalize(l.x * x + l.y * z + l.z * s.normal);
}

const int EVENTS = 28;
// \`sheen\` is the part of the light that panes reflect, which has no noise.
struct Seen { vec3 light, color, normal; float t, cover, sheen; };

Seen follow(vec3 o, vec3 d, vec2 place) {
  Seen seen = Seen(vec3(0.0), vec3(1.0), vec3(0.0), 0.0, 1.0, 0.0);
  vec3 weight = vec3(1.0);
  float density = -1.0;  // of the last direction, negative if it was the only one
  int own = -1;          // the solid that the ray starts on
  bool isInside = false; // and whether into it
  int depth = 0;         // solids of glass around the ray
  vec3 tint = vec3(1.0); // of the glass, for each angstrom
  int bounces = 0;
  bool isFirst = true;
  bool isOpen = false;
  float path = 0.0;
  for (int event = 0; event < EVENTS; event += 1) {
    Hit hit;
    bool isMet = !isOpen && trace(o, d, own, isInside, hit);
    float slope = dot(uTable.xyz, d);
    float down = uHasTable && depth == 0 && slope < -1e-5 && own != -2 ? (uTable.w - dot(uTable.xyz, o)) / slope : -1.0;
    bool isTable = !isOpen && down > 0.0 && (!isMet || down < hit.t);
    vec3 v = -d;
    vec3 w = uStudio * d;
    if (!isMet && !isTable) {
      vec3 light;
      if (bounces == 0 && isFirst) {
        light = uIsTransparent ? vec3(0.0) : backdrop(w, place);
        seen.cover = uIsTransparent ? 1.0 - brightness(weight) : 1.0;
      } else if (density < 0.0) {
        light = studioLight(w);
      } else {
        // Both ways of finding a box count by how good they are at it (Veach,
        // "Robust Monte Carlo methods for light transport simulation", 1997).
        float other = boxDensity(w);
        light = room(w) + (studioLight(w) - room(w)) * density * density / (density * density + other * other);
      }
      light *= weight;
      if (bounces > 0) light *= min(1.0, 12.0 / max(brightness(light), 1e-4));
      seen.light += light;
      return seen;
    }
    Surface s;
    vec3 normal;
    if (isTable) {
      hit.t = down;
      hit.id = -2;
      hit.isExit = false;
      normal = uTable.xyz;
      s = Surface(normal, uPaint, PLASTIC, uTableRoughness, 0.0, 0.1, uTableIndex);
    } else {
      normal = hit.normal;
      s = traceSurface(hit, o + hit.t * d);
    }
    vec3 p = o + hit.t * d;
    if (isFirst && isTable) {
      float fade = smoothstep(5.0 * uTableRadius, 14.0 * uTableRadius, length(p - uTablePlace));
      seen.light += backdrop(w, place) * weight * fade;
      weight *= 1.0 - fade;
      if (fade >= 1.0) return seen;
    }
    path += hit.t;
    if (depth > 0) weight *= pow(tint, vec3(hit.t));
    o = p;
    own = hit.id;

    if (s.kind == THIN) {
      // Panes reflect the studio alone. What they would show of the model is
      // too faint to be worth its noise.
      float share = thinGlass(-dot(d, normal), s.index);
      vec3 light = weight * share * studioLight(uStudio * reflect(d, normal));
      seen.light += light;
      weight *= (1.0 - share) * s.color;
      if (isFirst) {
        seen.color *= (1.0 - share) * s.color;
        seen.normal += 0.25 * normal;
        seen.sheen += brightness(light);
      }
      isInside = false;
      continue;
    }
    // What the denoiser tells surfaces apart by: panes count a little.
    if (isFirst) { seen.normal += normal; seen.t = path; }
    if (s.kind == GLASS) {
      isFirst = false;
      isInside = !hit.isExit;
      if (!hit.isExit) {
        float r = fetchRow(uPrimitives, 3 * hit.id).w;
        if (depth == 0) {
          float cosine = -dot(d, normal);
          if (next2().x < fresnelGlass(cosine, s.index)) {
            d = reflect(d, normal);
            density = -1.0;
            isInside = false;
            continue;
          }
          d = refract(d, normal, 1.0 / s.index);
        }
        density = -1.0;
        depth += 1;
        tint = pow(s.color, vec3(0.5 / r));
      } else if (depth > 0) {
        depth -= 1;
        if (depth == 0) {
          float cosine = dot(d, normal);
          density = -1.0;
          if (next2().x < fresnelGlass(cosine, 1.0 / s.index)) {
            d = reflect(d, normal);
            depth = 1;
            isInside = true;
            continue;
          }
          d = refract(d, -normal, s.index);
        }
      }
      continue;
    }

    isInside = false;
    // Bonds are plugged into bores, so there is air and no glass around them.
    depth = 0;
    Layers y = layersOf(s, v);
    // How much light comes back in total: what is left without it is smooth.
    if (isFirst) seen.color *= mix(s.kind == METAL ? y.share : y.share + (1.0 - y.share) * s.color, vec3(1.0), y.coat);
    isFirst = false;
    // At the rim, a growing share of rays see the unobstructed studio.
    // Use the same choice for both ways of finding a lamp.
    float coverage = shadowWeight(p);
    isOpen = coverage < 1.0 && next2().x >= coverage;
    if (bounces < 7) {
      // Light straight from one of the boxes.
      vec3 toBox = sampleBoxes(next2());
      vec3 l = transpose(uStudio) * toBox;
      if (dot(l, normal) > 0.0 && dot(l, s.normal) > 0.0) {
        float own_;
        vec3 share = reflectance(s, y, v, l, own_);
        float found = boxDensity(toBox);
        vec3 light = weight * share * (studioLight(toBox) - room(toBox)) * found / (found * found + own_ * own_);
        if (largest(light) > 1e-4) {
          if (bounces > 0) light *= min(1.0, 12.0 / max(brightness(light), 1e-4));
          seen.light += light * (isOpen ? vec3(1.0) : passing(o, l, hit.id));
        }
      }
    }
    vec2 u = next2();
    vec3 l = sampleSurface(s, y, v, u, next2().x);
    if (dot(l, normal) <= 0.0) return seen;
    vec3 share = reflectance(s, y, v, l, density);
    if (density <= 0.0) return seen;
    weight *= share / density;
    bounces += 1;
    if (bounces > 2) {
      float chance = min(0.95, largest(weight));
      if (next2().x >= chance) return seen;
      weight /= chance;
    }
    d = l;
  }
  return seen;
}
`;

export const PATH = `${HEAD}${CAMERA}${PRIMITIVES}${SURFACES}${STUDIO}${MATERIALS}${FACES}${GLASSES}${SAMPLES}${TRACE}${PATHS}
uniform vec4 uWindow; // the part of the picture that is drawn: place and size
uniform sampler2D uSum0, uSum1, uSum2;
uniform ivec2 uCorner;
uniform vec2 uSize;
uniform int uSample;
layout(location = 0) out vec4 sum0; // light, share that is covered
layout(location = 1) out vec4 sum1; // color, square of the brightness
layout(location = 2) out vec4 sum2; // normal as seen, inverse distance, sheen
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy) + uCorner;
  gIndex = uint(uSample);
  gPixel = scramble(uint(pixel.x) + scramble(uint(pixel.y)));
  gDimension = 0u;
  vec2 place = (vec2(pixel) + next2()) / uSize;
  vec3 o, d;
  cameraRay(place, o, d);
  if (uAperture > 0.0) {
    vec2 u = next2();
    vec2 at = uAperture * sqrt(u.x) * vec2(cos(2.0 * PI * u.y), sin(2.0 * PI * u.y));
    vec3 there = o + d * uFocus / -dot(d, uBack);
    o += at.x * uRight + at.y * uUp;
    d = normalize(there - o);
  }
  Seen seen = follow(o, d, uWindow.xy + place * uWindow.zw);
  if (any(isnan(seen.light)) || any(isinf(seen.light))) seen.light = vec3(0.0);
  sum0 = vec4(seen.light, seen.cover);
  sum1 = vec4(seen.color, square(brightness(seen.light) - seen.sheen));
  sum2 = vec4(dot(seen.normal, uRight), dot(seen.normal, uUp), seen.t > 0.0 ? 1.0 / seen.t : 0.0, seen.sheen);
  if (uSample == 0) return; // the textures still hold another picture
  sum0 += texelFetch(uSum0, pixel, 0);
  sum1 += texelFetch(uSum1, pixel, 0);
  sum2 += texelFetch(uSum2, pixel, 0);
}`;

// The denoiser: neighbors are averaged in five rounds that reach further and
// further, as long as they belong to the same surface and differ no more than
// by their noise (Dammertz et al., "Edge-avoiding a-trous wavelet transform",
// 2010; Schied et al., "Spatiotemporal variance-guided filtering", 2017). The
// noise is known from the samples, so the more there are, the less it does.
export const PREPARE = `${HEAD}
uniform sampler2D uSum0, uSum1, uSum2, uCounts;
uniform float uTile;
out vec4 result; // light without the color of the surface, variance
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float n = max(1.0, texelFetch(uCounts, pixel / int(uTile), 0).r);
  vec4 light = texelFetch(uSum0, pixel, 0) / n;
  vec4 more = texelFetch(uSum1, pixel, 0) / n;
  vec3 color = max(more.rgb, vec3(0.05));
  light.rgb -= texelFetch(uSum2, pixel, 0).a / n;
  float mean = brightness(light.rgb);
  float scale = brightness(color);
  result = vec4(light.rgb / color, max(0.0, more.a - mean * mean) / n / (scale * scale));
}`;
export const SMOOTH = `${HEAD}
uniform sampler2D uLight, uSum1, uSum2, uCounts;
uniform float uTile;
uniform int uStep;
out vec4 result;
float countAt(ivec2 pixel) { return max(1.0, texelFetch(uCounts, pixel / int(uTile), 0).r); }
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(uLight, 0);
  vec4 here = texelFetch(uLight, pixel, 0);
  float n = countAt(pixel);
  vec4 shape = texelFetch(uSum2, pixel, 0) / n;
  // The noise of the noise is large at first, so it is averaged.
  float variance = 0.0;
  float total = 0.0;
  for (int y = -1; y <= 1; y += 1) {
    for (int x = -1; x <= 1; x += 1) {
      float w = float((2 - abs(x)) * (2 - abs(y)));
      variance += w * texelFetch(uLight, clamp(pixel + ivec2(x, y), ivec2(0), size - 1), 0).a;
      total += w;
    }
  }
  float noise = sqrt(max(variance / total, 1e-8));
  float level = brightness(here.rgb);
  const float kernel[3] = float[3](0.375, 0.25, 0.0625);
  vec4 sum = here * kernel[0] * kernel[0];
  total = kernel[0] * kernel[0];
  for (int y = -2; y <= 2; y += 1) {
    for (int x = -2; x <= 2; x += 1) {
      if (x == 0 && y == 0) continue;
      ivec2 other = pixel + uStep * ivec2(x, y);
      if (any(lessThan(other, ivec2(0))) || any(greaterThanEqual(other, size))) continue;
      vec4 there = texelFetch(uLight, other, 0);
      vec4 form = texelFetch(uSum2, other, 0) / countAt(other);
      float far = abs(shape.z - form.z) / (0.004 * float(uStep) * max(shape.z, form.z) + 1e-6);
      vec2 bend = shape.xy - form.xy;
      float w = kernel[abs(x)] * kernel[abs(y)]
        * exp(-abs(brightness(there.rgb) - level) / (3.0 * noise) - min(far, 20.0) * 0.5 - 12.0 * dot(bend, bend));
      sum += vec4(there.rgb * w, there.a * w * w);
      total += w;
    }
  }
  result = vec4(sum.rgb / total, sum.a / (total * total));
}`;
export const RESTORE = `${HEAD}
uniform sampler2D uLight, uSum0, uSum1, uSum2, uCounts;
uniform float uTile;
uniform bool uIsPlain;
out vec4 result;
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float n = max(1.0, texelFetch(uCounts, pixel / int(uTile), 0).r);
  vec4 plain = texelFetch(uSum0, pixel, 0) / n;
  vec3 color = max(texelFetch(uSum1, pixel, 0).rgb / n, vec3(0.05));
  float sheen = texelFetch(uSum2, pixel, 0).a / n;
  result = uIsPlain ? plain : vec4(max(texelFetch(uLight, pixel, 0).rgb * color + sheen, 0.0), plain.a);
}`;

// The noise that is left in each tile, relative to its brightness as the eye
// sees it.
export const REST = `${HEAD}
uniform sampler2D uSum0, uSum1, uSum2, uCounts;
uniform float uTile;
out vec4 result;
void main() {
  ivec2 tile = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(uSum0, 0);
  float n = max(1.0, texelFetch(uCounts, tile, 0).r);
  float sum = 0.0;
  float total = 0.0;
  int step_ = max(1, int(uTile) / 16);
  for (int i = 0; i < 256; i += 1) {
    ivec2 pixel = tile * int(uTile) + ivec2(i & 15, i >> 4) * step_ + (i * 7) % step_;
    if (any(greaterThanEqual(pixel, size))) continue;
    float mean = brightness(texelFetch(uSum0, pixel, 0).rgb) / n;
    float square_ = texelFetch(uSum1, pixel, 0).a / n;
    float moving = mean - texelFetch(uSum2, pixel, 0).a / n;
    sum += max(0.0, square_ - moving * moving) / n / square(mean + 0.05);
    total += 1.0;
  }
  result = vec4(total > 0.0 ? sqrt(sum / total) : 0.0);
}`;
