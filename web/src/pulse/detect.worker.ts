/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/wasm";
import mjs from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { FaceDetector, type Session } from "./detector";

/**
 * Face detection off the main thread. YuNet takes 10-40 ms a frame, which would
 * otherwise make every animation on the page stutter while the camera runs.
 */

export type Request =
  | { type: "load"; model: string }
  | { type: "detect"; id: number; pixels: ArrayBuffer; width: number; height: number; scale: number };

export type Reply =
  | { type: "ready" }
  | { type: "faces"; id: number; faces: Awaited<ReturnType<FaceDetector["detect"]>> }
  | { type: "error"; message: string };

ort.env.wasm.wasmPaths = { mjs, wasm };
ort.env.wasm.numThreads = 1;

let detector: FaceDetector | null = null;
const reply = (message: Reply) => self.postMessage(message);

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  try {
    if (data.type === "load") {
      const session = await ort.InferenceSession.create(data.model, { executionProviders: ["wasm"] });
      detector = new FaceDetector(session as unknown as Session, (d, dims) => new ort.Tensor("float32", d, dims));
      reply({ type: "ready" });
    } else if (detector) {
      const pixels = { data: new Uint8ClampedArray(data.pixels), width: data.width, height: data.height };
      reply({ type: "faces", id: data.id, faces: await detector.detect(pixels, data.scale) });
    }
  } catch (err) {
    reply({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
