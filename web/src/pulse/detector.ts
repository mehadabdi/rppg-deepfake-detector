import { detectorInput, type Pixels } from "./sample";
import { decode, type Face, type Outputs } from "./yunet";

/** The part of an onnxruntime InferenceSession this needs, so tests can pass in the Node build. */
export interface Session {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
}

export type MakeTensor = (data: Float32Array, dims: number[]) => unknown;

/** YuNet on a downscaled copy of the frame, with results in full-frame pixels. */
export class FaceDetector {
  constructor(
    private readonly session: Session,
    private readonly tensor: MakeTensor,
  ) {}

  /** `scale` is how much smaller `small` is than the frame the faces should be reported in. */
  async detect(small: Pixels, scale: number): Promise<Face[]> {
    const input = detectorInput(small);
    const raw = await this.session.run({ input: this.tensor(input.tensor, [1, 3, input.height, input.width]) });
    const outputs: Outputs = {};
    for (const [name, value] of Object.entries(raw)) outputs[name] = value.data as ArrayLike<number>;
    return decode(outputs, input.width, input.height).map((face) => ({
      box: face.box.map((v) => v / scale) as Face["box"],
      landmarks: face.landmarks.map(([x, y]) => [x / scale, y / scale] as const) as unknown as Face["landmarks"],
      score: face.score,
    }));
  }
}
