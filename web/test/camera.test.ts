import { afterEach, expect, test, vi } from "vitest";
import { PulseCamera } from "../src/pulse/camera";

afterEach(() => vi.unstubAllGlobals());

/** A browser that waits for permission and never finishes loading the face detector. */
function slowBrowser() {
  const camera = { stop: vi.fn() };
  const detector = { terminate: vi.fn() };
  let allow = () => {};
  const permission = new Promise((resolve) => (allow = () => resolve({ getTracks: () => [camera] })));
  vi.stubGlobal("window", { isSecureContext: true });
  vi.stubGlobal("location", { href: "https://pulsechecks.app/" });
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: () => permission } });
  vi.stubGlobal(
    "Worker",
    class {
      addEventListener() {}
      postMessage() {}
      terminate = detector.terminate;
    },
  );
  const video = { srcObject: null, play: vi.fn(async () => {}) };
  return { camera, detector, video, allow };
}

test("leaving while the face detector loads turns the camera off", async () => {
  const { camera, detector, video, allow } = slowBrowser();
  const visit = new AbortController();
  const opening = PulseCamera.open(video as unknown as HTMLVideoElement, "yunet.onnx", visit.signal);
  allow();
  await vi.waitFor(() => expect(video.play).toHaveBeenCalled());
  expect(camera.stop).not.toHaveBeenCalled();

  visit.abort();
  await expect(opening).rejects.toThrow();
  expect(camera.stop).toHaveBeenCalled();
  expect(detector.terminate).toHaveBeenCalled();
  expect(video.srcObject).toBeNull();
});

test("leaving before the camera is allowed turns it off as soon as it opens", async () => {
  const { camera, video, allow } = slowBrowser();
  const visit = new AbortController();
  const opening = PulseCamera.open(video as unknown as HTMLVideoElement, "yunet.onnx", visit.signal);
  visit.abort();
  allow();
  await expect(opening).rejects.toThrow();
  expect(camera.stop).toHaveBeenCalled();
});
