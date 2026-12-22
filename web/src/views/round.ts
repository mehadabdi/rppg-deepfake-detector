import type { Answer } from "../ui/deck";

export const ROUNDS = 10;
/** AI clips in a game of ten. It varies, so nobody can count their way to the last answers. */
const AI_CLIPS = [4, 5, 6];

interface Choice {
  src: string;
  truth: Answer;
}

function shuffled<T>(items: readonly T[]): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Ten clips for a game. The ones in `seen` (oldest first) only come back when the new ones run out. */
export function pickRound<T extends Choice>(clips: readonly T[], seen: readonly string[]): T[] {
  const order = shuffled(clips).sort((a, b) => seen.lastIndexOf(a.src) - seen.lastIndexOf(b.src));
  const of = (truth: Answer) => order.filter((clip) => clip.truth === truth);
  const unseen = (truth: Answer) => of(truth).filter((clip) => !seen.includes(clip.src)).length;
  const allNew = AI_CLIPS.filter((n) => n <= unseen("ai") && ROUNDS - n <= unseen("real"));
  const [ai] = shuffled(allNew.length ? allNew : AI_CLIPS);
  return shuffled([...of("ai").slice(0, ai), ...of("real").slice(0, ROUNDS - ai)]);
}
