// Films to keep: every frame is drawn as long as it takes, so that they are
// smooth on slow computers, too. The browser encodes the frames, and `makeMp4`
// puts them into a file (ISO/IEC 14496-12 and 14496-15).

import { quasiRandom } from "./math.js";
import { nextFrame } from "./picture.js";

export const RATE = 60; // frames per second
const SAMPLES = 8; // for each frame, against edges and noise
const SAMPLES_AT_ONCE = 2; // so that the computer stays usable
const BITS_PER_PIXEL = 0.16;
// H.264 is what presentations and phones play; not every browser can write it.
const CODECS = ["avc1.640033", "avc1.4d0033", "vp09.00.51.08"];

async function findConfig(size) {
  if (globalThis.VideoEncoder) {
    for (const codec of CODECS) {
      const bitrate = Math.round(BITS_PER_PIXEL * size.width * size.height * RATE);
      const config = { codec, ...size, bitrate, framerate: RATE, ...(codec.startsWith("avc1") && { avc: { format: "avc" } }) };
      if ((await VideoEncoder.isConfigSupported(config)).supported) return config;
    }
  }
  throw new Error("This browser cannot write films.");
}

// Returns an MP4 file. `stage` is the same as for `takePicture`, and
// `place(i)` moves its camera to where it is in frame i. Draws on the canvas,
// which needs to have an even number of pixels on both sides.
export async function takeFilm({ gpu, raster, finish, scene, camera, studio, lens }, { nFrames, place, report, signal }) {
  const { width, height } = gpu.canvas;
  const config = await findConfig({ width, height });
  const samples = [];
  let format = null;
  let problem = null;
  const encoder = new VideoEncoder({
    output(chunk, { decoderConfig }) {
      format ??= decoderConfig;
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, isKey: chunk.type === "key" });
    },
    error(error) { problem = error; },
  });
  encoder.configure(config);
  try {
    raster.resize(width, height);
    while (!raster.probe(8)) await nextFrame(gpu, signal);
    for (let i = 0; i < nFrames; i += 1) {
      place(i);
      let view;
      for (let k = 0; k < SAMPLES; k += 1) {
        const [x, y] = quasiRandom(k);
        view = camera.view(scene, { hasTable: studio.hasTable, shift: [(2 * x - 1) / width, (2 * y - 1) / height] });
        raster.render(view, { isStill: k > 0, share: 1 / (k + 1) });
        if (k % SAMPLES_AT_ONCE === SAMPLES_AT_ONCE - 1) await nextFrame(gpu, signal);
      }
      finish.develop(null, raster.focus(view, lens), { exposure: studio.exposure });
      const frame = new VideoFrame(gpu.canvas, { timestamp: Math.round((1e6 * i) / RATE), duration: Math.round(1e6 / RATE) });
      encoder.encode(frame, { keyFrame: i % RATE === 0 });
      frame.close();
      while (encoder.encodeQueueSize > 2 && !problem) await nextFrame(gpu, signal);
      if (problem) throw problem;
      report((i + 1) / nFrames);
    }
    await encoder.flush();
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
  return new Blob([makeMp4(samples, { width, height, codec: config.codec, format })], { type: "video/mp4" });
}

// ---------------------------------------------------------------------- file

function join(parts) {
  const whole = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    whole.set(part, at);
    at += part.length;
  }
  return whole;
}
const u8 = (...values) => Uint8Array.from(values);
const u16 = (...values) => u8(...values.flatMap((v) => [v >> 8, v & 255]));
const u32 = (...values) => u8(...values.flatMap((v) => [v >>> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255]));
const text = (string) => new TextEncoder().encode(string);
function box(type, ...parts) {
  const body = join(parts);
  return join([u32(body.length + 8), text(type), body]);
}

const TICKS = 15360; // per second
const UPRIGHT = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);
// Numbers of color spaces (ITU-T H.273).
const PRIMARIES = { bt709: 1, bt470bg: 5, smpte170m: 6 };
const TRANSFERS = { bt709: 1, smpte170m: 6, "iec61966-2-1": 13 };
const MATRICES = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6 };

// `samples` holds the frames in the order in which they are shown.
function makeMp4(samples, { width, height, codec, format }) {
  const { primaries, transfer, matrix, fullRange } = format.colorSpace ?? {};
  const colors = [PRIMARIES[primaries] ?? 2, TRANSFERS[transfer] ?? 2, MATRICES[matrix] ?? 2];
  const step = TICKS / RATE;
  const duration = step * samples.length;
  const isAvc = codec.startsWith("avc1");
  const setup = isAvc
    ? box("avcC", new Uint8Array(format.description))
    : box("vpcC", u32(1 << 24), u8(0, 51, (8 << 4) | (1 << 1) | (fullRange ? 1 : 0), ...colors), u16(0));
  const entry = box(
    isAvc ? "avc1" : "vp09", u16(0, 0, 0, 1), u32(0, 0, 0, 0), u16(width, height), u32(0x480000, 0x480000, 0), u16(1),
    new Uint8Array(32), u16(24, 0xffff), setup, box("colr", text("nclx"), u16(...colors), u8(fullRange ? 128 : 0)),
  );
  const keys = samples.flatMap(({ isKey }, i) => (isKey ? [i + 1] : []));
  const tables = (start) => box(
    "stbl", box("stsd", u32(0, 1), entry), box("stts", u32(0, 1, samples.length, step)), box("stss", u32(0, keys.length, ...keys)),
    box("stsc", u32(0, 1, 1, samples.length, 1)), box("stsz", u32(0, 0, samples.length, ...samples.map(({ data }) => data.length))),
    box("stco", u32(0, 1, start)),
  );
  const head = (start) => join([
    box("ftyp", text("isom"), u32(512), text(isAvc ? "isomiso2avc1mp41" : "isomiso2mp41")),
    box(
      "moov",
      box("mvhd", u32(0, 0, 0, TICKS, duration, 0x10000), u16(0x100, 0), u32(0, 0), UPRIGHT, new Uint8Array(24), u32(2)),
      box(
        "trak", box("tkhd", u32(3, 0, 0, 1, 0, duration, 0, 0), u16(0, 0, 0, 0), UPRIGHT, u32(width * 65536, height * 65536)),
        box(
          "mdia", box("mdhd", u32(0, 0, 0, TICKS, duration), u16(0x55c4, 0)),
          box("hdlr", u32(0, 0), text("vide"), u32(0, 0, 0), text("PORMAKE\0")),
          box("minf", box("vmhd", u32(1, 0, 0)), box("dinf", box("dref", u32(0, 1), box("url ", u32(1)))), tables(start)),
        ),
      ),
    ),
  ]);
  const start = head(0).length + 8;
  return join([head(start), box("mdat", ...samples.map(({ data }) => data))]);
}
