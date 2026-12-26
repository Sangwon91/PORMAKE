// Shaders that turn light into the picture on the screen: smoothing over
// several frames, the lens, and the film.

import { CAMERA, HEAD, RANDOM } from "./glsl-common.js";

// Mixes each frame with the frames before it, found where the same point was
// (Karis, "High quality temporal supersampling", 2014). Colors that no
// neighbor has now are drawn toward the neighbors (Salvi, "An excursion in
// temporal supersampling", 2016). Without motion, this is a plain average.
export const TEMPORAL = `${HEAD}${CAMERA}
uniform sampler2D uColor, uHistory;
uniform usampler2D uGeometry;
uniform vec2 uSize;
uniform mat4 uBefore, uTableBefore; // where the last frame showed a point
uniform float uShare;  // of the new frame
uniform bool uIsStill;
uniform float uTrust;  // in the history, 1 as a rule
out vec4 result;

vec3 toLuma(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), 0.5 * (c.r - c.b), dot(c, vec3(-0.25, 0.5, -0.25))); }
vec3 fromLuma(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

// A sharper look into the history than linear filtering (Catmull and Rom, in
// five reads as in Jimenez, "Filmic SMAA", 2016).
vec4 fetchHistory(vec2 place) {
  vec2 size = vec2(textureSize(uHistory, 0));
  vec2 at = place * size;
  vec2 middle = floor(at - 0.5) + 0.5;
  vec2 f = at - middle;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 p0 = (middle - 1.0) / size;
  vec2 p3 = (middle + 2.0) / size;
  vec2 p12 = (middle + w2 / w12) / size;
  vec4 sum = textureLod(uHistory, vec2(p12.x, p0.y), 0.0) * w12.x * w0.y + textureLod(uHistory, vec2(p0.x, p12.y), 0.0) * w0.x * w12.y
    + textureLod(uHistory, p12, 0.0) * w12.x * w12.y + textureLod(uHistory, vec2(p3.x, p12.y), 0.0) * w3.x * w12.y
    + textureLod(uHistory, vec2(p12.x, p3.y), 0.0) * w12.x * w3.y;
  float total = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(sum / total, 0.0);
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  vec4 now = texelFetch(uColor, pixel, 0);
  vec2 place = gl_FragCoord.xy / uSize;
  if (uIsStill) {
    result = mix(textureLod(uHistory, place, 0.0), now, uShare);
    return;
  }
  // The edges of a part move with the part and not with what is behind it.
  ivec2 closest = pixel;
  float nearest = 1e9;
  vec3 mean = vec3(0.0);
  vec3 squares = vec3(0.0);
  for (int y = -1; y <= 1; y += 1) {
    for (int x = -1; x <= 1; x += 1) {
      ivec2 other = clamp(pixel + ivec2(x, y), ivec2(0), ivec2(uSize) - 1);
      uvec4 there = texelFetch(uGeometry, other, 0);
      float t = there.z == 0u ? 1e8 : uintBitsToFloat(there.y);
      if (t < nearest) { nearest = t; closest = other; }
      vec3 c = toLuma(texelFetch(uColor, other, 0).rgb);
      mean += c / 9.0;
      squares += c * c / 9.0;
    }
  }
  vec2 before = place;
  if (nearest < 1e7) {
    vec3 o, d;
    cameraRay((vec2(closest) + 0.5) / uSize, o, d);
    bool isTable = texelFetch(uGeometry, closest, 0).z == 0xffffffffu;
    vec4 q = (isTable ? uTableBefore : uBefore) * vec4(o + nearest * d, 1.0);
    before += 0.5 + 0.5 * q.xy / q.w - (vec2(closest) + 0.5) / uSize;
  }
  if (any(lessThan(before, vec2(0.0))) || any(greaterThan(before, vec2(1.0)))) {
    result = now;
    return;
  }
  vec4 old = fetchHistory(before);
  vec3 half_ = (1.0 + 0.6 * uTrust) * sqrt(max(squares - mean * mean, 0.0)) + 1e-4;
  vec3 c = toLuma(old.rgb) - mean;
  float outside = max(1.0, max(abs(c.x) / half_.x, max(abs(c.y) / half_.y, abs(c.z) / half_.z)));
  old.rgb = fromLuma(mean + c / mix(outside, 1.0, clamp(uTrust - 1.0, 0.0, 1.0)));
  // Bright spots count less, or they flicker.
  float wNow = uShare / (1.0 + dot(now.rgb, vec3(0.33)));
  float wOld = (1.0 - uShare) / (1.0 + dot(old.rgb, vec3(0.33)));
  result = (now * wNow + old * wOld) / (wNow + wOld);
}`;

// Depth of field: every pixel collects from the neighbors that are blurred
// far enough to reach it. What is behind never spreads over what is in focus.
export const LENS = `${HEAD}${CAMERA}${RANDOM}
uniform sampler2D uColor;
uniform usampler2D uGeometry;
uniform vec2 uSize;
uniform float uAperture, uFocus;
uniform float uWidest; // blur in pixels
out vec4 result;
const int TAPS = 48;
float blurAt(uint bits, bool isFar, vec2 place, out float z) {
  vec3 o, d;
  cameraRay(place, o, d);
  z = isFar ? 1e6 : uintBitsToFloat(bits) * -dot(d, uBack);
  float radius = uAperture * abs(z - uFocus) / (z * uFocus * uTan.y) * 0.5 * uSize.y;
  return min(radius, uWidest);
}
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  // Lines thinner than a pixel are not in the geometry of every frame, so the
  // nearest part around counts.
  uvec4 here = uvec4(0u);
  for (int i = 0; i < 9; i += 1) {
    ivec2 other = clamp(pixel + ivec2(i % 3, i / 3) - 1, ivec2(0), ivec2(uSize) - 1);
    uvec4 there = texelFetch(uGeometry, other, 0);
    if (there.z != 0u && (here.z == 0u || uintBitsToFloat(there.y) < uintBitsToFloat(here.y))) here = there;
  }
  float z;
  float blur = max(0.5, blurAt(here.y, here.z == 0u, gl_FragCoord.xy / uSize, z));
  vec4 sum = texelFetch(uColor, pixel, 0) / (blur * blur);
  float total = 1.0 / (blur * blur);
  float each = uWidest * uWidest / float(TAPS);
  for (int k = 0; k < TAPS; k += 1) {
    vec2 offset = spiral(k, TAPS, 0.0) * uWidest;
    vec2 at = gl_FragCoord.xy + offset;
    ivec2 other = clamp(ivec2(at), ivec2(0), ivec2(uSize) - 1);
    uvec4 there = texelFetch(uGeometry, other, 0);
    float zz;
    float reach = max(0.5, blurAt(there.y, there.z == 0u, at / uSize, zz));
    if (zz > z + 0.05) reach = min(reach, blur);
    float weight = each * smoothstep(-0.75, 0.75, reach - length(offset)) / (reach * reach);
    sum += weight * texelFetch(uColor, other, 0);
    total += weight;
  }
  result = sum / total;
}`;

// Light that spreads in the lens around bright spots, in halves of the size
// (Jimenez, 2014, as above).
export const BLOOM_DOWN = `${HEAD}
uniform sampler2D uColor;
out vec4 result;
void main() {
  vec2 step = 1.0 / vec2(textureSize(uColor, 0));
  vec2 at = 2.0 * gl_FragCoord.xy * step;
  vec4 sum = 0.5 * textureLod(uColor, at, 0.0);
  for (int i = 0; i < 4; i += 1) sum += 0.125 * textureLod(uColor, at + step * (2.0 * vec2(i & 1, i >> 1) - 1.0) * 1.5, 0.0);
  result = min(sum, 60.0);
}`;
export const BLOOM_UP = `${HEAD}
uniform sampler2D uColor, uFiner;
uniform vec2 uSize;
out vec4 result;
void main() {
  vec2 step = 1.0 / vec2(textureSize(uColor, 0));
  vec2 at = gl_FragCoord.xy / uSize;
  vec4 sum = vec4(0.0);
  for (int y = -1; y <= 1; y += 1) {
    for (int x = -1; x <= 1; x += 1) {
      sum += float((2 - abs(x)) * (2 - abs(y))) / 16.0 * textureLod(uColor, at + step * vec2(x, y), 0.0);
    }
  }
  result = mix(texelFetch(uFiner, ivec2(gl_FragCoord.xy), 0), sum, 0.6);
}`;

// From light to the numbers of the screen. The curve is that of film: linear
// in the middle and slowly bent toward white. It acts on the strongest of
// red, green and blue, so that elements keep their hue; only what is far too
// bright gets paler, as in a photograph.
export const FILM = `${HEAD}
uniform sampler2D uColor, uFrom, uBloom;
uniform float uMix;       // share of uColor, the rest is uFrom
uniform float uExposure, uGlare;
uniform vec2 uSize;
uniform bool uIsForFile;
uniform bool uIsLinear;   // no film at all, for tests
uniform bool uHasMarks;
uniform usampler2D uGeometry;
uniform sampler2D uPrimitives;
uniform vec3 uMark;       // color of marks, as on the screen
uniform float uMarkWidth;
uniform vec2 uMarkShift;  // of uGeometry against the picture, as in uShift
out vec4 result;

float film(float x) {
  const float straight = 0.62;
  x = x * x / (x + 0.006);
  return x < straight ? x : 1.0 - (1.0 - straight) * exp(-(x - straight) / (1.0 - straight));
}
const uint TABLE = 0xffffffffu; // as in glsl-raster.js
bool isMarked(uint id) {
  if (id == 0u || id == TABLE) return false;
  int row = 3 * int(id) - 1;
  return texelFetch(uPrimitives, ivec2(row & 2047, row >> 11), 0).w > 0.5;
}
// How much of a pixel the line around all marked things covers. The share of
// marked pixels nearby tells how far away their edge is, as if it was blurred;
// so the line is smooth although a pixel is either marked or not.
float lineAt(vec2 at) {
  ivec2 size = textureSize(uGeometry, 0);
  ivec2 pixel = ivec2(at);
  uvec4 here = texelFetch(uGeometry, clamp(pixel, ivec2(0), size - 1), 0);
  float spread = 0.5 * uMarkWidth;
  // A wide line is as smooth with every second pixel, and takes less than half of the time.
  int stride = max(1, int(uMarkWidth / 3.0));
  int reach = stride * int(ceil((uMarkWidth + 0.5) / float(stride)));
  float marked = 0.0;
  float all = 0.0;
  float nearest = 1e9;
  uint id = 0u;
  bool isIn = false;
  for (int y = -reach; y <= reach; y += stride) {
    for (int x = -reach; x <= reach; x += stride) {
      ivec2 other = pixel + ivec2(x, y);
      uvec4 there = texelFetch(uGeometry, clamp(other, ivec2(0), size - 1), 0);
      if (there.z != id) {
        id = there.z;
        isIn = isMarked(id);
      }
      vec2 away = vec2(other) + 0.5 - at;
      float weight = exp(-0.5 * dot(away, away) / (spread * spread));
      all += weight;
      if (!isIn) continue;
      marked += weight;
      nearest = min(nearest, uintBitsToFloat(there.y));
    }
  }
  if (marked == 0.0) return 0.0;
  // Not over what is in front of them.
  if (here.z != 0u && !isMarked(here.z) && uintBitsToFloat(here.y) < nearest) return 0.0;
  float share = clamp(marked / all, 1e-4, 1.0 - 1e-4);
  float outside = spread * log((1.0 - share) / share) / 1.7; // of a straight edge, about
  return smoothstep(-0.5, 0.4, outside) * (1.0 - smoothstep(uMarkWidth - 0.5, uMarkWidth + 0.5, outside));
}
void main() {
  vec2 place = gl_FragCoord.xy / uSize;
  if (uIsForFile) place.y = 1.0 - place.y;
  vec4 light = mix(textureLod(uFrom, place, 0.0), textureLod(uColor, place, 0.0), uMix);
  if (uIsLinear) { result = light; return; }
  float alpha = light.a; // glare does not make anything see-through
  light = mix(light, textureLod(uBloom, place, 0.0), uGlare);
  vec3 c = uExposure * light.rgb / max(light.a, 1e-4);
  float peak = max(largest(c), 1e-6);
  float shown = film(peak);
  float pale = 1.0 - 1.0 / (0.16 * max(0.0, peak - shown) + 1.0);
  c = mix(c * shown / peak, vec3(shown), pale);
  c = mix(12.92 * c, 1.055 * pow(max(c, 0.0), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
  // A trace of grain, against bands in smooth backgrounds.
  float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  c += grain / 255.0;
  if (uHasMarks) {
    float line = lineAt((place + 0.5 * uMarkShift) * vec2(textureSize(uGeometry, 0)));
    c = mix(c, uMark, line);
    alpha = mix(alpha, 1.0, line);
  }
  result = vec4(uIsForFile ? c : c * alpha, alpha);
}`;

// Takes a picture over, in another size.
export const COPY = `${HEAD}
uniform sampler2D uColor;
uniform vec2 uSize;
out vec4 result;
void main() { result = textureLod(uColor, gl_FragCoord.xy / uSize, 0.0); }`;
