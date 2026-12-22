import { finePointer, reducedMotion } from "../motion/reduced";
import { inView, read, wave, type Mode } from "../pulse/analysis";
import { BeatFinder } from "../pulse/beats";
import { PulseCamera, type FrameView } from "../pulse/camera";
import { judge, type Reason } from "../pulse/gate";
import { StripChart, SpectrumChart } from "../ui/charts";
import { conceal, reveal } from "../ui/handoff";
import { LiquidHeart } from "../ui/heart";
import { magnetic } from "../ui/magnetic";
import { ProgressButton } from "../ui/progress-button";
import { SquashToggle } from "../ui/toggle";

const MEASURE_SECONDS = 30;
/** Shorter windows mostly find noise. */
const FIRST_READING_SECONDS = 8;
/** Window for the steadiness check. */
const STEADY_SECONDS = 10;
const TRACE_SECONDS = 8;
/** Time without a face before saying so. */
const FACE_PATIENCE_MS = 3000;
/** Max opacity of the amplify tint. */
const PEAK_TINT = 0.42;
/** Max fill level of the heart. */
const FULL = 0.72;
const MODEL = "models/yunet.onnx";

const OFF = "Camera off. Press the button to measure again.";
const HOLD = "Hold still and keep your face in the light.";
const NO_FACE = "No face in view. Move into the frame and face the light.";
const MISSED = "Your face was out of view for most of that. Stay in the frame for the whole 30 seconds and try again.";

/** Follows a best guess. */
const HINTS: Record<Reason, string> = {
  noise:
    "The signal was weak, so treat the number as rough. More light on your face usually helps, ideally from a window in front of you.",
  unsteady: "The reading kept moving, which usually means the head moved. Rest your arms and try again for a better one.",
  light:
    "The wall behind you was pulsing at the same rate, so this could be a flickering light or screen instead of your heart. Daylight works best.",
  face: "Your face was out of view for part of it. Stay in the frame for the whole 30 seconds for a better one.",
};

interface Session {
  /** camera time once its settings are locked, earlier samples don't count */
  after: number;
  /** first sample with a face in it */
  start: number | null;
  /** page time a face was last in view */
  seen: number;
  readings: { t: number; bpm: number }[];
  timer: number;
}

type Box = [number, number, number, number];

/** object-fit: cover mapping from video to element pixels. */
function cover(vw: number, vh: number, w: number, h: number) {
  const scale = Math.max(w / vw, h / vh);
  return { scale, dx: (w - vw * scale) / 2, dy: (h - vh * scale) / 2 };
}

function sizeCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = Math.min(2, devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  return ctx;
}

export function live(root: HTMLElement, dot: HTMLElement) {
  const $ = <T extends Element>(selector: string) => root.querySelector<T>(selector)!;
  const stage = $<HTMLElement>(".stage");
  const video = $<HTMLVideoElement>(".stage__video");
  const overlay = $<HTMLCanvasElement>(".stage__overlay");
  const tint = $<HTMLCanvasElement>(".stage__tint");
  const badge = $<HTMLElement>(".stage__badge");
  const gainText = $<HTMLElement>("[data-gain]");
  const bpmLine = $<HTMLElement>(".readout__bpm");
  const bpmValue = $<HTMLElement>("[data-bpm]");
  const statusBox = $<HTMLElement>(".readout__status");
  const statusText = $<HTMLElement>("[data-status]");
  const stopButton = $<HTMLButtonElement>('[data-action="stop"]');
  const gameLink = $<HTMLElement>(".live__game");

  const measure = new ProgressButton($<HTMLButtonElement>('[data-action="measure"]'));
  magnetic(measure.button, $(".progress-button__label"));
  const heart = new LiquidHeart($(".readout__heart"));
  const trace = new StripChart($("[data-trace]"));
  const spectrum = new SpectrumChart($("[data-spectrum]"));
  const boxes = new SquashToggle($('[data-switch="boxes"]'));
  const amplify = new SquashToggle($('[data-switch="amplify"]'), (on) => {
    badge.hidden = !on;
    if (!on) sizeCanvas(tint);
  });

  let camera: PulseCamera | null = null;
  let session: Session | null = null;
  // a result is on screen
  let done = false;
  let beats: BeatFinder | null = null;
  let mode: Mode = "color";
  // set while the camera is starting
  let opening: AbortController | null = null;

  spectrum.draw(null, null, false);
  trace.draw(null);

  const say = (text: string) => {
    // screen readers repeat a status that is set again
    if (statusText.textContent !== text) statusText.textContent = text;
  };

  const showBpm = (bpm: number | null, tone: "idle" | "tentative" | "clear") => {
    bpmValue.textContent = bpm === null ? "– –" : String(Math.round(bpm));
    bpmLine.dataset.tone = tone;
  };

  const offerGame = () => {
    gameLink.hidden = false;
  };

  const resetResult = () => {
    done = false;
    gameLink.hidden = true;
    beats = null;
    mode = "color";
    amplify.set(false);
    amplify.disabled = true;
    badge.hidden = true;
    sizeCanvas(tint);
  };

  async function open(): Promise<boolean> {
    const { signal } = (opening = new AbortController());
    measure.button.disabled = true;
    conceal(statusBox);
    say("Starting the camera and the face detector.");
    try {
      camera = await PulseCamera.open(video, MODEL, signal);
    } catch (err) {
      if (signal.aborted) say(OFF);
      else {
        say(err instanceof Error ? err.message : "The camera couldn't start.");
        offerGame();
      }
      await reveal(statusBox);
      return false;
    } finally {
      opening = null;
      measure.button.disabled = false;
    }
    camera.onFrame = frame;
    stage.dataset.camera = "on";
    stopButton.hidden = false;
    say("Looking for your face.");
    await reveal(statusBox);
    return true;
  }

  function close(): void {
    cancel();
    camera?.close();
    camera = null;
    stage.dataset.camera = "off";
    stopButton.hidden = true;
    resetResult();
    sizeCanvas(overlay);
    trace.draw(null);
    spectrum.draw(null, null, false);
    showBpm(null, "idle");
    heart.fill(0.08);
    say(OFF);
  }

  function start(): void {
    if (!camera) return;
    resetResult();
    showBpm(null, "idle");
    spectrum.draw(null, null, false);
    heart.fill(0.08);
    const active = camera;
    const next: Session = { after: Infinity, start: null, seen: performance.now(), readings: [], timer: window.setInterval(tick, 250) };
    session = next;
    void active.lockSettings().finally(() => (next.after = active.now));
    measure.start("Stop measuring");
    say(HOLD);
  }

  function cancel(): void {
    if (!session) return;
    clearInterval(session.timer);
    session = null;
    void camera?.unlockSettings();
    measure.finish("Find my heartbeat");
    say("Looking for your face.");
  }

  function tick(): void {
    if (!camera || !session) return;
    const { latest } = camera;
    if (latest?.found) {
      session.seen = performance.now();
      if (latest.t > session.after) session.start ??= latest.t;
    }
    say(performance.now() - session.seen > FACE_PATIENCE_MS ? NO_FACE : HOLD);
    if (session.start === null) return;

    const elapsed = camera.now - session.start;
    measure.progress(elapsed / MEASURE_SECONDS);
    heart.fill(0.08 + (FULL - 0.08) * Math.min(1, elapsed / MEASURE_SECONDS));
    if (elapsed >= FIRST_READING_SECONDS) {
      const reading = read(camera.since(session.start));
      if (reading) {
        session.readings.push({ t: elapsed, bpm: reading.face.bpm });
        showBpm(reading.face.bpm, "tentative");
        spectrum.draw(reading.face.spectrum, reading.face.bpm, false);
      }
    }
    if (elapsed >= MEASURE_SECONDS) finish();
  }

  function finish(): void {
    if (!camera || !session || session.start === null) return;
    const { start: t0, readings } = session;
    clearInterval(session.timer);
    session = null;
    done = true;
    // keep settings locked for the amplify view
    const samples = camera.since(t0).filter((s) => s.t <= t0 + MEASURE_SECONDS);
    const whole = read(samples);
    const verdict =
      whole &&
      judge({
        bpm: whole.face.bpm,
        snrDb: whole.face.snrDb,
        recentBpm: readings.filter((r) => r.t >= MEASURE_SECONDS - STEADY_SECONDS).map((r) => r.bpm),
        wall: whole.wall,
        faceShare: whole.faceShare,
      });
    // if the face left the frame, guess from the longest stretch it was in
    const reading = verdict && !verdict.clear && verdict.reason === "face" ? read(inView(samples)) : whole;

    if (!verdict || !reading || reading.seconds < FIRST_READING_SECONDS) {
      showBpm(null, "idle");
      say(MISSED);
      heart.fill(0.3);
      measure.finish("Try again", offerGame);
      return;
    }
    const { bpm } = reading.face;
    showBpm(bpm, verdict.clear ? "clear" : "tentative");
    spectrum.draw(reading.face.spectrum, bpm, verdict.clear);
    say(
      verdict.clear
        ? "Found it. One rhythm stands well clear of the noise, and it held steady."
        : `Best guess: about ${Math.round(bpm)} BPM. ${HINTS[verdict.reason]}`,
    );
    mode = reading.mode;
    beats = new BeatFinder(bpm);
    amplify.disabled = false;
    amplify.set(true);
    boxes.set(false); // so the boxes don't cover the face it's about to show
    measure.finish("Measure again", offerGame);
  }

  function frame(view: FrameView): void {
    const ctx = sizeCanvas(overlay);
    if (!view.box || !view.regions) {
      if (!session && !done && !opening) say("Looking for your face.");
      return;
    }
    if (!session && !done && statusText.textContent === "Looking for your face.") {
      say("Ready. Press the button and hold still for 30 seconds.");
    }
    const map = cover(view.width, view.height, overlay.clientWidth, overlay.clientHeight);
    if (boxes.on) drawBoxes(ctx, map, view.box, Object.values(view.regions));

    const recent = camera!.since(camera!.now - TRACE_SECONDS);
    const pulse = wave(recent, mode);
    trace.draw(pulse?.values ?? null);
    if (!pulse || !beats) return;

    if (beats.update(pulse.values, pulse.fps, pulse.end).length) {
      heart.slosh();
      dot.classList.add("is-beat");
      setTimeout(() => dot.classList.remove("is-beat"), 120);
    }
    if (amplify.on) drawTint(map, view.box, BeatFinder.level(pulse.values, pulse.fps), pulse.values);
  }

  function drawBoxes(ctx: CanvasRenderingContext2D, map: ReturnType<typeof cover>, box: Box, regions: readonly (readonly number[])[]): void {
    const { scale, dx, dy } = map;
    ctx.fillStyle = "rgb(196 34 63 / 0.38)";
    for (const [x0, y0, x1, y1] of regions) ctx.fillRect(dx + x0 * scale, dy + y0 * scale, (x1 - x0) * scale, (y1 - y0) * scale);
    const [x, y, w, h] = [dx + box[0] * scale, dy + box[1] * scale, box[2] * scale, box[3] * scale];
    const arm = Math.min(w, h) * 0.18;
    ctx.strokeStyle = "rgb(248 244 244 / 0.9)";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [cx, cy, sx, sy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
      ctx.moveTo(cx + sx * arm, cy);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx, cy + sy * arm);
    }
    ctx.stroke();
  }

  /** Tint the face with the pulse, one second behind live. */
  function drawTint(map: ReturnType<typeof cover>, box: Box, level: number, values: ArrayLike<number>): void {
    const ctx = sizeCanvas(tint);
    const { scale, dx, dy } = map;
    const cx = dx + (box[0] + box[2] / 2) * scale;
    const cy = dy + (box[1] + box[3] * 0.48) * scale;
    const rx = box[2] * scale * 0.62;
    const ry = box[3] * scale * 0.7;
    // only the rising half of each beat
    const alpha = PEAK_TINT * Math.max(0, Math.min(1, level / 1.3)) ** 1.5;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
    glow.addColorStop(0, `rgb(196 34 63 / ${alpha})`);
    glow.addColorStop(0.7, `rgb(196 34 63 / ${alpha * 0.8})`);
    glow.addColorStop(1, "rgb(196 34 63 / 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();

    // gain for the label
    let rms = 0;
    for (let i = 0; i < values.length; i++) rms += values[i] * values[i];
    rms = Math.sqrt(rms / values.length);
    if (rms > 0) gainText.textContent = String(Math.max(10, Math.round((PEAK_TINT * 0.87) / (1.3 * rms) / 10) * 10));
  }

  measure.button.addEventListener("click", async () => {
    if (session) return cancel();
    if (opening) return;
    // on a phone, bring the face, the bar and the number onto one screen
    if (!finePointer()) stage.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth" });
    if (!camera && !(await open())) return;
    start();
  });
  stopButton.addEventListener("click", close);

  const leave = () => {
    opening?.abort();
    if (camera) close();
  };
  window.addEventListener("pagehide", leave);

  return { leave };
}
