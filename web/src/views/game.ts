import clips from "../data/game.json";
import results from "../data/results.json";
import { type Answer, SwipeCard } from "../ui/deck";
import { conceal, reveal } from "../ui/handoff";
import { HoldButton } from "../ui/hold";
import { share } from "../ui/share";
import { pickRound } from "./round";

const GAME_URL = "https://pulsechecks.app/#game";

interface Clip {
  src: string;
  truth: Answer;
  /** AI clips only */
  generator: string | null;
  credit: string;
  /** Rhythm detector score, 0-1. >= 0.5 means AI. */
  detector: number | null;
}

function detectorRight(clip: Clip): boolean | null {
  return clip.detector === null ? null : clip.detector >= 0.5 === (clip.truth === "ai");
}

/** How the detector did on the same clips. */
function versus(score: number, round: Clip[]): string {
  const detector = round.filter((clip) => detectorRight(clip)).length;
  if (score > detector) return `You beat the detector. It got ${detector}.`;
  return score === detector ? "The detector got the same." : `The detector got ${detector}.`;
}

function overall(): string {
  const check = results.external as { n: { generated: number; real: number }; detectors: { key: string; generated: number; real: number }[] } | null;
  const rhythm = check?.detectors.find((d) => d.key === "rhythm");
  if (!check || !rhythm) return "";
  const pct = (k: number, n: number) => `${Math.round((k / n) * 100)}%`;
  return ` Across all ${check.n.generated + check.n.real} clips it was tested on, the detector caught ${pct(rhythm.generated, check.n.generated)} of the AI ones and wrongly flagged ${pct(rhythm.real, check.n.real)} of the real ones.`;
}

/** A card and the clip it's showing. */
interface Slot {
  card: HTMLElement;
  video: HTMLVideoElement;
  note: HTMLElement;
  swipe: SwipeCard;
  clip: Clip | null;
}

function makeSlot(onAnswer: (clip: Clip, answer: Answer) => void): Slot {
  const card = document.createElement("article");
  card.className = "card";
  card.innerHTML = `
    <span class="card__note" aria-hidden="true"></span>
    <video class="card__video" muted loop playsinline preload="auto"></video>
    <span class="card__lean card__lean--ai" aria-hidden="true">AI</span>
    <span class="card__lean card__lean--real" aria-hidden="true">Real</span>`;
  const slot: Slot = {
    card,
    video: card.querySelector("video")!,
    note: card.querySelector<HTMLElement>(".card__note")!,
    swipe: new SwipeCard(card, (answer) => slot.clip && onAnswer(slot.clip, answer)),
    clip: null,
  };
  return slot;
}

export function game(root: HTMLElement) {
  const deck = root.querySelector<HTMLElement>("[data-deck]")!;
  const count = root.querySelector<HTMLElement>("[data-count]")!;
  const revealBox = root.querySelector<HTMLElement>(".game__reveal")!;
  const revealText = root.querySelector<HTMLElement>("[data-reveal]")!;
  const choices = root.querySelector<HTMLElement>(".game__choices")!;
  const why = root.querySelector<HTMLElement>(".game__why")!;
  const holds = [...root.querySelectorAll<HTMLButtonElement>(".hold")].map(
    (button) => new HoldButton(button, () => front.swipe.throw(button.dataset.answer as Answer)),
  );

  let round: Clip[] = [];
  /** every clip dealt so far, oldest first */
  const seen: string[] = [];
  let index = 0;
  let score = 0;
  let open = false;

  // two cards take turns: after about 16 <video> elements on a page, iPhones stop showing new ones
  let front = makeSlot(answered);
  let back = makeSlot(answered);
  let retry = 0;
  for (const { video } of [front, back]) {
    video.addEventListener("error", () => {
      clearTimeout(retry);
      retry = window.setTimeout(play, 2000);
    });
  }

  function load(slot: Slot, clip: Clip | null): void {
    slot.clip = clip;
    slot.card.hidden = !clip;
    slot.note.textContent = "Loading clip";
    if (clip) {
      slot.video.src = clip.src;
    } else {
      slot.video.removeAttribute("src");
      slot.video.load(); // lets go of the old clip
    }
  }

  /** Phones don't load a clip until it plays, so the one underneath plays for a moment too. */
  function play(): void {
    if (!open) return;
    for (const slot of [front, back]) {
      if (!slot.clip) continue;
      if (slot.video.error) slot.video.load();
      slot.video.play().then(
        () => slot === back && slot.video.pause(),
        (e: DOMException) => {
          if (e.name === "NotAllowedError") slot.note.textContent = "Tap to play"; // Low Power Mode
        },
      );
    }
  }

  function deal(): void {
    if (index >= round.length) return finish();
    count.textContent = `Clip ${index + 1} of ${round.length}`;
    if (index === 0) load(front, round[0]);
    else [front, back] = [back, front];
    load(back, round[index + 1] ?? null);
    for (const slot of [front, back]) {
      slot.swipe.reset();
      slot.card.classList.toggle("card--next", slot === back);
      slot.card.ariaHidden = String(slot === back);
    }
    front.card.ariaLabel = `Clip ${index + 1}`;
    holds.forEach((h) => h.reset());
    play();
  }

  async function answered(clip: Clip, answer: Answer): Promise<void> {
    const right = answer === clip.truth;
    if (right) score++;
    holds.forEach((h) => (h.button.disabled = true));
    conceal(revealBox);
    // the next clip is up by the time this shows, so say which one it's about
    const truth = `Clip ${index + 1} was ${clip.truth === "real" ? "real" : `AI, made with ${clip.generator}`}.`;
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
    setTimeout(() => {
      index++;
      holds.forEach((h) => (h.button.disabled = false));
      deal();
    }, 650);
    await reveal(revealBox);
  }

  function finish(): void {
    load(front, null);
    count.textContent = "";
    choices.hidden = true;
    why.hidden = false;
    const end = document.createElement("div");
    end.className = "game__final";
    end.innerHTML = `
      <p class="game__score">You got ${score} of ${round.length}.</p>
      <p class="reveal__detail">${versus(score, round)}</p>
      <div class="game__next">
        <button class="button" type="button" data-share>Share my score</button>
        <button class="button button--quiet" type="button" data-again>Play again</button>
      </div>
      <p class="game__copied" role="status"></p>
      <p class="reveal__detail">These clips were picked to be hard to judge by eye.${overall()} <a href="#how">How it works</a> explains what it looks for.</p>`;
    const copied = end.querySelector<HTMLElement>(".game__copied")!;
    const text = `I got ${score}/${round.length} on Real or AI. Can you ${score === round.length ? "match" : "beat"} me?`;
    end.querySelector("[data-share]")!.addEventListener("click", async () => {
      const result = await share(text, GAME_URL);
      if (result === "copied") copied.textContent = "Copied. Paste it in a comment or a message.";
      if (result === "failed") copied.textContent = `${text} ${GAME_URL}`;
    });
    end.querySelector("[data-again]")!.addEventListener("click", start);
    deck.replaceChildren(end);
  }

  function start(): void {
    round = pickRound(clips as Clip[], seen);
    seen.push(...round.map((clip) => clip.src));
    index = 0;
    score = 0;
    choices.hidden = false;
    why.hidden = true;
    revealBox.dataset.state = "idle";
    deck.replaceChildren(front.card, back.card);
    deal();
  }

  // phones pause video when you switch apps, and in Low Power Mode it only starts from a touch
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) play();
  });
  for (const type of ["touchend", "click"]) root.addEventListener(type, play);

  return {
    enter(): void {
      open = true;
      if (!round.length) start();
      else play();
    },
    leave(): void {
      open = false;
      for (const { video } of [front, back]) video.pause();
    },
  };
}
