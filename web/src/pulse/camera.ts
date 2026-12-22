import type { Reply, Request } from "./detect.worker";
import type { RGB } from "./pos";
import { regionRects, touches, wallRects, type Landmarks, type Rect, type Region } from "./regions";
import { faceColor, wallColor, type Pixels } from "./sample";
import { FaceTracker } from "./tracker";

/** Same detect width as the research code. */
const DETECT_WIDTH = 480;
const KEEP_SECONDS = 45;
const STALE_SECONDS = 0.5;
/** Time for new settings to show in the picture. */
const SETTLE_MS = 400;
/** Time for auto exposure to find its level again. */
const AUTO_MS = 1000;
/** Longest wait for a camera that doesn't answer. */
const LOCK_TIMEOUT_MS = 4000;
/** Locking shouldn't change the brightness by more than this. */
const MAX_JUMP = 0.15;

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export interface Sample {
  t: number;
  face: RGB;
  walls: [RGB, RGB];
  /** whether the face box touched each wall corner */
  covered: [boolean, boolean];
  /** detector saw the face recently */
  found: boolean;
}

export interface FrameView {
  width: number;
  height: number;
  box: [number, number, number, number] | null;
  landmarks: Landmarks | null;
  regions: Record<Region, Rect> | null;
  found: boolean;
}

export class CameraError extends Error {
  constructor(
    public readonly kind: "blocked" | "missing" | "unsupported" | "busy" | "model",
    message: string,
  ) {
    super(message);
  }
}

function cameraError(err: unknown): CameraError {
  const name = err instanceof DOMException ? err.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return new CameraError("blocked", "Camera access is blocked. Allow it for this site and try again. If you're inside another app, open pulsechecks.app in Safari or Chrome.");
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return new CameraError("missing", "No camera was found on this device.");
  }
  if (name === "NotReadableError") {
    return new CameraError("busy", "Another app is using the camera. Close it, then try again.");
  }
  return new CameraError("missing", "The camera couldn't start.");
}

/** Image capture constraints missing from the TS DOM types. */
interface ImageControls {
  exposureMode?: string | string[];
  whiteBalanceMode?: string | string[];
  focusMode?: string | string[];
  exposureTime?: number;
  colorTemperature?: number;
  focusDistance?: number;
}

interface FrameMeta {
  mediaTime: number;
  captureTime?: number;
}

function context(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new CameraError("missing", "This browser can't read camera frames.");
  return ctx;
}

function union(rects: Rect[], width: number, height: number): Rect {
  let [x0, y0, x1, y1] = [width, height, 0, 0];
  for (const r of rects) {
    x0 = Math.min(x0, r[0]);
    y0 = Math.min(y0, r[1]);
    x1 = Math.max(x1, r[2]);
    y1 = Math.max(y1, r[3]);
  }
  return [Math.max(0, x0), Math.max(0, y0), Math.min(width, x1), Math.min(height, y1)];
}

function read(ctx: CanvasRenderingContext2D, [x0, y0, x1, y1]: Rect): Pixels {
  const width = Math.max(1, x1 - x0);
  const height = Math.max(1, y1 - y0);
  return { data: ctx.getImageData(x0, y0, width, height).data, width, height, left: x0, top: y0 };
}

/** Webcam capture: tracks the face and records skin and wall colors per frame. Runs entirely on-device. */
export class PulseCamera {
  readonly samples: Sample[] = [];
  onFrame: ((view: FrameView) => void) | null = null;

  private readonly full = context(document.createElement("canvas"));
  private readonly small = context(document.createElement("canvas"));
  private readonly tracker = new FaceTracker();
  private detecting = false;
  private lastSeen = -Infinity;
  /** whether the last detection had a face, however long it took */
  private inFrame = false;
  private nextId = 0;
  private closed = false;
  // picked on the first frame so clocks never mix
  private clock: "capture" | "media" | "page" | null = null;
  private lastT = -Infinity;
  private locked = false;
  private lockable = true;
  // goes up on every unlock, so a lock still in progress knows to stop
  private unlocks = 0;
  private released = Promise.resolve();

  private constructor(
    private readonly video: HTMLVideoElement,
    private readonly stream: MediaStream,
    private readonly worker: Worker,
  ) {
    worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
      this.detecting = false;
      this.inFrame = data.type === "faces" && data.faces.length > 0;
      if (this.inFrame) this.lastSeen = performance.now() / 1000;
      if (data.type === "faces") this.tracker.update(data.faces);
    });
    this.schedule();
  }

  /** `signal` turns the camera off if the visitor leaves while it's still starting. */
  static async open(video: HTMLVideoElement, modelUrl: string, signal: AbortSignal): Promise<PulseCamera> {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new CameraError("unsupported", "This browser can't use the camera. Open pulsechecks.app in Safari or Chrome.");
    }
    const worker = new Worker(new URL("./detect.worker.ts", import.meta.url), { type: "module" });
    const ready = new Promise<void>((resolve, reject) => {
      const failed = () => reject(new CameraError("model", "The face detector didn't load. Reload the page to try again."));
      worker.addEventListener("error", failed);
      worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
        if (data.type === "ready") resolve();
        if (data.type === "error") failed();
      });
      worker.postMessage({ type: "load", model: new URL(modelUrl, location.href).href } satisfies Request);
    });
    const left = new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    left.catch(() => {}); // it may reject before anything waits on it

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30 },
          resizeMode: "none",
        } as MediaTrackConstraints,
      });
    } catch (err) {
      worker.terminate();
      throw cameraError(err);
    }
    try {
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await Promise.race([left, video.play().then(() => ready)]);
    } catch (err) {
      stream.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
      worker.terminate();
      throw err instanceof CameraError ? err : cameraError(err);
    }
    return new PulseCamera(video, stream, worker);
  }

  close(): void {
    this.closed = true;
    this.worker.terminate();
    this.video.srcObject = null;
    const stop = () => this.stream.getTracks().forEach((t) => t.stop());
    // back to auto first, so the next app doesn't find the camera locked
    void Promise.race([this.unlockSettings(), wait(SETTLE_MS)]).finally(stop);
  }

  /** Lock exposure, white balance and focus where supported (mostly Chrome). Auto adjustments drown out the pulse. */
  lockSettings(): Promise<void> {
    return Promise.race([this.lock(), wait(LOCK_TIMEOUT_MS)]);
  }

  private async lock(): Promise<void> {
    const track = this.stream.getVideoTracks()[0];
    if (!track?.getCapabilities || !this.lockable) return;
    const again = this.locked;
    const released = this.unlockSettings();
    const { unlocks } = this;
    const stale = () => this.closed || unlocks !== this.unlocks;
    if (again) {
      // the light may have changed since the last measurement
      await released;
      await wait(AUTO_MS);
      if (stale()) return;
    }

    const caps = track.getCapabilities() as MediaTrackCapabilities & ImageControls;
    const now = track.getSettings() as MediaTrackSettings & ImageControls;
    const can = (modes: string | string[] | undefined) => (Array.isArray(modes) ? modes.includes("manual") : modes === "manual");
    const controls: ImageControls[] = [];
    if (can(caps.exposureMode)) controls.push({ exposureMode: "manual", exposureTime: now.exposureTime });
    if (can(caps.whiteBalanceMode)) controls.push({ whiteBalanceMode: "manual", colorTemperature: now.colorTemperature });
    if (can(caps.focusMode)) controls.push({ focusMode: "manual", focusDistance: now.focusDistance });
    if (!controls.length) return;

    const before = this.level();
    this.locked = true;
    // one at a time so one failure doesn't block the rest
    for (const control of controls) {
      await track.applyConstraints({ advanced: [control as MediaTrackConstraintSet] }).catch(() => {});
      if (stale()) return;
    }
    await wait(SETTLE_MS);
    if (stale()) return;
    // some webcams report the wrong exposure time, and locking to it turns the picture dark or white
    if (before > 0 && Math.abs(this.level() / before - 1) > MAX_JUMP) {
      this.lockable = false;
      await this.unlockSettings();
      await wait(AUTO_MS);
    }
  }

  /** Resolves once the camera is back on auto. */
  unlockSettings(): Promise<void> {
    this.unlocks++;
    if (this.locked) {
      this.locked = false;
      this.released = this.auto();
    }
    return this.released;
  }

  private async auto(): Promise<void> {
    const track = this.stream.getVideoTracks()[0];
    const caps = track.getCapabilities() as MediaTrackCapabilities & ImageControls;
    const auto: ImageControls = {};
    const has = (modes: string | string[] | undefined) => Array.isArray(modes) && modes.includes("continuous");
    if (has(caps.exposureMode)) auto.exposureMode = "continuous";
    if (has(caps.whiteBalanceMode)) auto.whiteBalanceMode = "continuous";
    if (has(caps.focusMode)) auto.focusMode = "continuous";
    await track.applyConstraints({ advanced: [auto as MediaTrackConstraintSet] }).catch(() => {});
  }

  /** Mean brightness of the current picture. */
  private level(): number {
    const { width, height } = this.small.canvas;
    this.small.drawImage(this.video, 0, 0, width, height);
    const { data } = this.small.getImageData(0, 0, width, height);
    let sum = 0;
    for (let i = 0; i < data.length; i += 4) sum += data[i] + data[i + 1] + data[i + 2];
    return sum / data.length;
  }

  since(t: number): Sample[] {
    let i = this.samples.length;
    while (i > 0 && this.samples[i - 1].t >= t) i--;
    return this.samples.slice(i);
  }

  get latest(): Sample | undefined {
    return this.samples[this.samples.length - 1];
  }

  /** Camera time, 0 before the first face. */
  get now(): number {
    return this.latest?.t ?? 0;
  }

  private schedule(): void {
    if (this.closed) return;
    const video = this.video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta: FrameMeta) => void) => number;
    };
    if (video.requestVideoFrameCallback) {
      video.requestVideoFrameCallback((now, meta) => this.frame(this.frameTime(now, meta)));
    } else {
      let last = -1;
      const poll = () => {
        if (this.closed) return;
        if (video.currentTime !== last) {
          last = video.currentTime;
          this.frame(performance.now() / 1000);
        } else requestAnimationFrame(poll);
      };
      requestAnimationFrame(poll);
    }
  }

  /** Frame time in seconds: capture time if available, else media time, else page clock. */
  private frameTime(now: number, meta: FrameMeta): number {
    if (!this.clock) {
      this.clock = meta.captureTime && meta.captureTime > 0 ? "capture" : meta.mediaTime > 0 ? "media" : "page";
    }
    // NaN = skip the frame
    if (this.clock === "capture") return meta.captureTime ? meta.captureTime / 1000 : NaN;
    if (this.clock === "media") return meta.mediaTime > 0 ? meta.mediaTime : NaN;
    return now / 1000;
  }

  private frame(t: number): void {
    if (this.closed) return;
    const { videoWidth: width, videoHeight: height } = this.video;
    try {
      // drop duplicate or out-of-order frames
      if (width && height && t > this.lastT) {
        this.lastT = t;
        this.capture(t, width, height);
      }
    } finally {
      // one bad frame shouldn't stop the camera
      this.schedule();
    }
  }

  private capture(t: number, width: number, height: number): void {
    const full = this.full.canvas;
    if (full.width !== width || full.height !== height) {
      full.width = width;
      full.height = height;
      const scale = Math.min(1, DETECT_WIDTH / width);
      this.small.canvas.width = Math.round(width * scale);
      this.small.canvas.height = Math.round(height * scale);
      this.tracker.reset();
    }
    this.full.drawImage(this.video, 0, 0, width, height);

    if (!this.detecting) {
      const { width: sw, height: sh } = this.small.canvas;
      this.small.drawImage(this.video, 0, 0, sw, sh);
      const pixels = this.small.getImageData(0, 0, sw, sh).data.buffer;
      this.detecting = true;
      this.worker.postMessage(
        { type: "detect", id: this.nextId++, pixels, width: sw, height: sh, scale: sw / width } satisfies Request,
        [pixels],
      );
    }

    const face = this.tracker.current();
    const found = this.inFrame || performance.now() / 1000 - this.lastSeen < STALE_SECONDS;
    if (!face) {
      this.onFrame?.({ width, height, box: null, landmarks: null, regions: null, found: false });
      return;
    }

    const regions = regionRects(face.landmarks, width, height);
    const corners = wallRects(width, height);
    const color = faceColor(read(this.full, union(Object.values(regions), width, height)), regions);
    const walls = corners.map((r) => wallColor(read(this.full, r), [r])) as [RGB | null, RGB | null];
    if (color && walls[0] && walls[1]) {
      this.samples.push({
        t,
        face: color,
        walls: [walls[0], walls[1]],
        covered: [touches(face.box, corners[0]), touches(face.box, corners[1])],
        found,
      });
      while (this.samples.length && this.samples[0].t < t - KEEP_SECONDS) this.samples.shift();
    }
    this.onFrame?.({ width, height, box: face.box, landmarks: face.landmarks, regions, found });
  }
}
