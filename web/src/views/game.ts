import clips from "../data/game.json";
import results from "../data/results.json";
import { type Answer, SwipeCard } from "../ui/deck";
import { conceal, reveal } from "../ui/handoff";
import { HoldButton } from "../ui/hold";

interface Clip {
  src: string;
  truth: Answer;
  /** For AI clips, the generator that made it. */
  generator: string | null;
  credit: string;
  /** The rhythm detector's score for these same 4 seconds, 0 to 1. At 0.5 or more it called the clip AI. */
  detector: number | null;
}

/** Whether the detector called the clip right, or null if it has no score for it. */
function detectorRight(clip: Clip): boolean | null {
  return clip.detector === null ? null : clip.detector >= 0.5 === (clip.truth === "ai");
}

const ROUNDS = 10;

/** How the rhythm detector did on every clip of the outside check, for scale: these clips were picked to be hard by eye. */
function overall(): string {
  const check = results.external as { n: { generated: number; real: number }; detectors: { key: string; generated: number; real: number }[] } | null;
  const rhythm = check?.detectors.find((d) => d.key === "rhythm");
  if (!check || !rhythm) return "";
  const pct = (k: number, n: number) => `${Math.round((k / n) * 100)}%`;
  return ` Across all ${check.n.generated + check.n.real} clips it was tested on, it caught ${pct(rhythm.generated, check.n.generated)} of the AI ones and wrongly flagged ${pct(rhythm.real, check.n.real)} of the real ones.`;
}

function shuffled<T>(items: readonly T[]): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function cardFor(clip: Clip, index: number): HTMLElement {
  const card = document.createElement("article");
  card.className = "card";
  card.setAttribute("aria-label", `Clip ${index + 1}`);
  card.innerHTML = `
    <video class="card__video" muted loop playsinline preload="auto"></video>
    <span class="card__lean card__lean--ai" aria-hidden="true">AI</span>
    <span class="card__lean card__lean--real" aria-hidden="true">Real</span>`;
  card.querySelector("video")!.src = clip.src;
  return card;
}

export function game(root: HTMLElement) {
  const deck = root.querySelector<HTMLElement>("[data-deck]")!;
  const count = root.querySelector<HTMLElement>("[data-count]")!;
  const revealBox = root.querySelector<HTMLElement>(".game__reveal")!;
  const revealText = root.querySelector<HTMLElement>("[data-reveal]")!;
  const choices = root.querySelector<HTMLElement>(".game__choices")!;
  const holds = [...root.querySelectorAll<HTMLButtonElement>(".hold")].map(
    (button) => new HoldButton(button, () => current?.swipe.throw(button.dataset.answer as Answer)),
  );

  let round: Clip[] = [];
  let index = 0;
  let score = 0;
  let current: { clip: Clip; card: HTMLElement; swipe: SwipeCard } | null = null;

  function deal(): void {
    deck.replaceChildren();
    current = null;
    if (index >= round.length) return finish();
    count.textContent = `Clip ${index + 1} of ${round.length}`;
    const next = round[index + 1];
    if (next) {
      const under = cardFor(next, index + 1);
      under.classList.add("card--next");
      under.setAttribute("aria-hidden", "true");
      deck.append(under);
    }
    const clip = round[index];
    const card = cardFor(clip, index);
    deck.append(card);
    const video = card.querySelector("video")!;
    void video.play().catch(() => {});
    current = { clip, card, swipe: new SwipeCard(card, (answer) => answered(clip, answer)) };
    holds.forEach((h) => h.reset());
  }

  async function answered(clip: Clip, answer: Answer): Promise<void> {
    const right = answer === clip.truth;
    if (right) score++;
    holds.forEach((h) => (h.button.disabled = true));
    conceal(revealBox);
    const truth = clip.truth === "real" ? "Real" : `AI, made with ${clip.generator}`;
    const detector =
      clip.detector === null
        ? ""
        : ` The detector scored it ${Math.round(clip.detector * 100)} out of 100 and called it ${clip.detector >= 0.5 ? "AI" : "real"}${detectorRight(clip) ? "" : ", which was wrong"}.`;
    revealText.innerHTML = "";
    const verdict = document.createElement("p");
    verdict.className = "reveal__verdict";
    verdict.dataset.truth = clip.truth;
    verdict.textContent = truth;
    const detail = document.createElement("p");
    detail.className = "reveal__detail";
    detail.textContent = `${right ? "You got it." : "Not this one."} ${clip.credit}.${detector}`;
    revealText.append(verdict, detail);
    // Let the card fly off before the next one takes its place.
    setTimeout(() => {
      index++;
      holds.forEach((h) => (h.button.disabled = false));
      deal();
    }, 650);
    await reveal(revealBox);
  }

  function finish(): void {
    count.textContent = "";
    choices.hidden = true;
    const detector = round.every((clip) => clip.detector !== null)
      ? `The detector got ${round.filter((clip) => detectorRight(clip)).length} of the same ${round.length}. These clips were picked to be hard to judge by eye.${overall()} `
      : "";
    const end = document.createElement("div");
    end.className = "game__final";
    end.innerHTML = `
      <p class="game__score">You got ${score} of ${round.length}.</p>
      <p class="reveal__detail">${detector}<a href="#how">How it works</a> explains what it looks for.</p>
      <button class="button" type="button">Play again</button>`;
    end.querySelector("button")!.addEventListener("click", start);
    deck.replaceChildren(end);
  }

  function start(): void {
    round = shuffled(clips as Clip[]).slice(0, ROUNDS);
    index = 0;
    score = 0;
    choices.hidden = false;
    revealBox.dataset.state = "idle";
    deal();
  }

  return {
    enter(): void {
      if (!round.length) start();
      else deck.querySelectorAll("video").forEach((v) => void v.play().catch(() => {}));
    },
    leave(): void {
      deck.querySelectorAll("video").forEach((v) => v.pause());
    },
  };
}
