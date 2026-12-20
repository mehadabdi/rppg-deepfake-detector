import type { Reply, Request } from "./detect.worker";
import type { RGB } from "./pos";
import { regionRects, touches, wallRects, type Landmarks, type Rect, type Region } from "./regions";
import { faceColor, wallColor, type Pixels } from "./sample";
import { FaceTracker } from "./tracker";

/** The research tracker detects on frames scaled to this width. */
const DETECT_WIDTH = 480;
/** How much history to keep. A measurement uses 30 s; the rest is slack. */
const KEEP_SECONDS = 45;
/** A detection older than this no longer counts as "the face is there". */
const STALE_SECONDS = 0.5;

export interface Sample {
  t: number;
  face: RGB;
  walls: [RGB, RGB];
  /** Whether each wall corner was touched by the (enlarged) face box in this frame. */
  covered: [boolean, boolean];
  /** Whether the detector actually saw the face recently, rather than the tracker holding its last spot. */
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
    public readonly kind: "blocked" | "missing" | "insecure" | "busy" | "model",
    message: string,
  ) {
    super(message);
  }
}

function cameraError(err: unknown): CameraError {
  const name = err instanceof DOMException ? err.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return new CameraError("blocked", "Camera access is blocked. Allow it in your browser's settings for this site, then try again.");
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return new CameraError("missing", "No camera was found on this device.");
  }
  if (name === "NotReadableError") {
    return new CameraError("busy", "Another app is using the camera. Close it, then try again.");
  }
  return new CameraError("missing", "The camera couldn't start.");
}

function context(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new CameraError("missing", "This browser can't read camera frames.");
  return ctx;
}

/** Smallest rectangle around several, kept inside the frame. */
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

/**
 * The webcam side of the live demo: frames in, face found and followed, and
 * the mean color of the skin regions and wall corners recorded for every frame.
 * Nothing leaves the page; the detector runs in a worker on this device.
 */
export class PulseCamera {
  readonly samples: Sample[] = [];
  onFrame: ((view: FrameView) => void) | null = null;

  private readonly full = context(document.createElement("canvas"));
  private readonly small = context(document.createElement("canvas"));
  private readonly tracker = new FaceTracker();
  private detecting = false;
  private lastSeen = -Infinity;
  private nextId = 0;
  private closed = false;

  private constructor(
    private readonly video: HTMLVideoElement,
    private readonly stream: MediaStream,
    private readonly worker: Worker,
  ) {
    worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
      if (data.type !== "faces") return;
      this.detecting = false;
      this.tracker.update(data.faces);
      if (data.faces.length) this.lastSeen = performance.now() / 1000;
    });
    this.schedule();
  }

  /** Ask for the camera and load the face detector, in parallel. */
  static async open(video: HTMLVideoElement, modelUrl: string): Promise<PulseCamera> {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new CameraError("insecure", "The camera needs a secure (https) page.");
    }
    const worker = new Worker(new URL("./detect.worker.ts", import.meta.url), { type: "module" });
    const ready = new Promise<void>((resolve, reject) => {
      worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
        if (data.type === "ready") resolve();
        if (data.type === "error") reject(new CameraError("model", "The face detector didn't load. Reload the page to try again."));
      });
      worker.postMessage({ type: "load", model: new URL(modelUrl, location.href).href } satisfies Request);
    });

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      });
    } catch (err) {
      worker.terminate();
      throw cameraError(err);
    }
    try {
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      await ready;
    } catch (err) {
      stream.getTracks().forEach((t) => t.stop());
      worker.terminate();
      throw err instanceof CameraError ? err : cameraError(err);
    }
    return new PulseCamera(video, stream, worker);
  }

  close(): void {
    this.closed = true;
    this.stream.getTracks().forEach((t) => t.stop());
    this.worker.terminate();
    this.video.srcObject = null;
  }

  /** Samples recorded at or after time `t` (seconds on the camera's clock). */
  since(t: number): Sample[] {
    let i = this.samples.length;
    while (i > 0 && this.samples[i - 1].t >= t) i--;
    return this.samples.slice(i);
  }

  get now(): number {
    return this.samples.length ? this.samples[this.samples.length - 1].t : 0;
  }

  private schedule(): void {
    if (this.closed) return;
    const video = this.video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
    };
    if (video.requestVideoFrameCallback) {
      video.requestVideoFrameCallback((now, meta) => this.frame(meta.mediaTime > 0 ? meta.mediaTime : now / 1000));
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

  private frame(t: number): void {
    const { videoWidth: width, videoHeight: height } = this.video;
    if (width && height) {
      this.capture(t, width, height);
    }
    this.schedule();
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
    const found = performance.now() / 1000 - this.lastSeen < STALE_SECONDS;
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
