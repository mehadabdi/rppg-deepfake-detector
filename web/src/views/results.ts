import data from "../data/results.json";
import { PillTabs } from "../ui/tabs";
import { SearchExpand } from "../ui/search";
import { reducedMotion } from "../motion/reduced";

type Detector = (typeof data.part2.detectors)[number];
type Generator = (typeof data.part2.generators)[number];

/** The outside check, as export_results.py writes it: null until it has been scored. */
interface OutsideCheck {
  n: { generated: number; real: number };
  q1_pass: { generated: number; real: number };
  /** How many clips of each kind the detector called AI. */
  detectors: { key: string; label: string; generated: number; real: number }[];
  generators: { name: string; n: number; called: Record<string, number> }[];
}

const outsideCheck = data.external as OutsideCheck | null;
const MODE = { I2V: "image to video", T2V: "text to video" } as const;
const AXIS = { min: 0.2, max: 1 };

const pct = (x: number) => `${Math.round(x * 100)}%`;
const at = (auc: number) => `${(((auc - AXIS.min) / (AXIS.max - AXIS.min)) * 100).toFixed(2)}%`;
/** Where a share of clips sits on a 0 to 100% axis. */
const along = (share: number) => `${(share * 100).toFixed(2)}%`;
const range = ([lo, hi]: number[]) => `${lo.toFixed(2)} to ${hi.toFixed(2)}`;

function html(strings: TemplateStringsArray, ...values: unknown[]): string {
  return strings.reduce((out, s, i) => out + s + (i < values.length ? String(values[i]) : ""), "");
}

function escape(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function axis(): string {
  const ticks = [0.25, 0.5, 0.75, 1].map(
    (t) => html`<span class="dots__tick${t === 0.5 ? " dots__tick--chance" : ""}" style="left:${at(t)}">${t === 0.5 ? "0.5, a coin flip" : t.toFixed(2)}</span>`,
  );
  return html`<div class="dots__row dots__row--axis"><span></span><div class="dots__axis">${ticks.join("")}</div></div>`;
}

/** One marker at a position along its axis, with what it stands for in words for the tooltip. */
function mark(shape: "solid" | "ring" | "diamond", left: string, label: string): string {
  return html`<span class="dot dot--${shape}" style="left:${left}" data-tip="${escape(label)}"></span>`;
}

function part1(): string {
  const rows = data.part1.map(
    (r) => html`
      <div class="dots__row">
        <span class="dots__label">${r.comparison}</span>
        <div class="dots__track">
          <span class="dots__span" style="left:${at(r.auc_95[0])};right:calc(100% - ${at(r.auc_95[1])})"></span>
          ${mark("solid", at(r.auc), `${r.comparison}: AUC ${r.auc.toFixed(2)} (95% interval ${range(r.auc_95)}), ${pct(r.balanced_accuracy)} balanced accuracy`)}
        </div>
        <span class="dots__figure">${pct(r.balanced_accuracy)}</span>
      </div>`,
  );
  return html`
    <h2 class="results__heading">Edited videos: the 2019 face swaps</h2>
    <p class="results__text">
      FaceForensics++ fakes, where a model rewrites part of a real video. 600 videos were held back until the method
      was fixed, then tested once. The dot is the AUC; the line is its 95% interval. The figure on the right is how
      often it was right, balancing real and fake.
    </p>
    <figure class="dots" aria-label="AUC on 600 held-out videos">
      <div class="dots__head"><span></span><span></span><span class="dots__figure">right</span></div>
      ${rows.join("")}
      ${axis()}
    </figure>
    <p class="results__text">
      The fakes don't give themselves away by lacking a pulse; they keep the real person's. What changes is the edited
      part of the face: the cheek pulse in NeuralTextures fakes is 25% weaker relative to the forehead, and the cheeks
      in Deepfakes flicker 3.8 times more.
    </p>`;
}

function detectorRows(): string {
  return data.part2.detectors
    .map((d: Detector) => {
      const lead = d.key === "rhythm";
      const values = [d.development.auc, d.held_out.auc, d.dfd.auc];
      return html`
        <div class="dots__row${lead ? " is-lead" : ""}">
          <span class="dots__label">${d.label}</span>
          <div class="dots__track">
            <span class="dots__span" style="left:${at(Math.min(...values))};right:calc(100% - ${at(Math.max(...values))})"></span>
            ${mark("solid", at(d.development.auc), `${d.label}, generators it trained on: AUC ${d.development.auc.toFixed(2)} (${range(d.development.auc_95)})`)}
            ${mark("ring", at(d.held_out.auc), `${d.label}, two new generators: AUC ${d.held_out.auc.toFixed(2)} (${range(d.held_out.auc_95)})`)}
            ${mark("diamond", at(d.dfd.auc), `${d.label}, new real videos (DFD): AUC ${d.dfd.auc.toFixed(2)} (${range(d.dfd.auc_95)})`)}
          </div>
        </div>`;
    })
    .join("");
}

function flaggedRows(): string {
  return data.part2.detectors
    .map(
      (d: Detector) => html`
        <div class="meter${d.key === "rhythm" ? " is-lead" : ""}">
          <span class="meter__label">${d.label}</span>
          <span class="meter__track"><span class="meter__bar" style="width:${pct(d.dfd_reals_flagged.share)}"></span></span>
          <span class="meter__figure">${pct(d.dfd_reals_flagged.share)}</span>
        </div>`,
    )
    .join("");
}

function detectorTable(): string {
  const rows = data.part2.detectors.map(
    (d: Detector) => html`<tr>
      <th scope="row">${d.label}</th>
      <td>${d.development.auc.toFixed(2)}</td><td>${d.held_out.auc.toFixed(2)}</td><td>${d.dfd.auc.toFixed(2)}</td>
      <td>${pct(d.dfd_reals_flagged.share)}</td></tr>`,
  );
  return html`
    <details class="results__table">
      <summary>Show these as a table</summary>
      <table>
        <thead><tr><th scope="col">Detector</th><th scope="col">Trained-on generators</th><th scope="col">New generators</th><th scope="col">New real videos</th><th scope="col">Real videos called AI</th></tr></thead>
        <tbody>${rows.join("")}</tbody>
      </table>
    </details>`;
}

function generatorRow(g: Generator): string {
  const beat =
    g.beat === "pass"
      ? g.beat_crf40 === "pass"
        ? "Beat passed all four checks, and survived heavy compression"
        : "Beat passed all four checks, gone after heavy compression"
      : "Beat couldn't be told apart from the video codec's own pattern";
  return html`
    <li class="generator" data-name="${escape(`${g.name} ${g.mode} ${MODE[g.mode as keyof typeof MODE]}`.toLowerCase())}">
      <p class="generator__name">${g.name} <span>${MODE[g.mode as keyof typeof MODE]}</span>${g.held_out ? html` <em>new to the detector</em>` : ""}</p>
      <p class="generator__beat" data-pass="${g.beat === "pass"}">${beat}</p>
      <p class="generator__auc">Rhythm detector AUC ${g.rhythm_auc !== null ? g.rhythm_auc.toFixed(2) : "n/a"}${g.held_out ? "" : ", on clips it held back from a generator it trained on"}</p>
    </li>`;
}

function part2(): string {
  const real = data.part2.q1_pass_real;
  const generated = data.part2.generators.map((g: Generator) => g.q1_pass_generated);
  return html`
    <h2 class="results__heading">Fully generated video</h2>
    <p class="results__text">
      Clips from eight open video generators, each compared with the real video it was made from. In 4-second clips,
      generated faces passed the pulse check about as often as real ones: ${pct(Math.min(...generated))} to
      ${pct(Math.max(...generated))} of generated clips, against ${pct(Math.min(...real))} to ${pct(Math.max(...real))}
      of real ones. So six detectors were trained on six of the generators and tested on what they had never seen.
    </p>
    <figure class="dots dots--detectors">
      <figcaption class="dots__legend">
        <span><span class="dot dot--solid"></span>Generators it trained on</span>
        <span><span class="dot dot--ring"></span>Two new generators</span>
        <span><span class="dot dot--diamond"></span>New real videos</span>
      </figcaption>
      ${detectorRows()}
      ${axis()}
    </figure>
    <p class="results__text">
      Most detectors do well on what they trained on and fall apart on anything new. The rhythm detector, which reads
      the beat some generators leave in how sharp each frame is, is the only one above chance on every test, though
      its scores are modest.
    </p>
    <h3 class="results__subheading">Real videos it called AI</h3>
    <p class="results__text">Out of ${data.part2.detectors[0].dfd_reals_flagged.n} real videos none of them had seen. Lower is better.</p>
    <div class="meters">${flaggedRows()}</div>
    <p class="results__text">
      CLIP looks best on the generators but calls 80% of new real videos AI: it mostly learned which dataset a video
      came from.
    </p>
    ${detectorTable()}

    <div class="results__lookup">
      <h3 class="results__subheading">Look up a generator</h3>
      <div class="search" data-search>
        <button class="search__toggle" type="button" aria-label="Search generators" aria-expanded="false" aria-controls="generator-search">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/></svg>
        </button>
        <input class="search__field" id="generator-search" type="search" placeholder="Try MAGI-1 or Sora" aria-label="Generator name" tabindex="-1" autocomplete="off" />
      </div>
    </div>
    <p class="results__text results__found" data-found aria-live="polite"></p>
    <ul class="generators" data-generators>${data.part2.generators.map(generatorRow).join("")}</ul>`;
}

const count = (k: number, n: number) => `${k} of ${n}`;

function shareAxis(): string {
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => html`<span class="dots__tick" style="left:${along(t)}">${pct(t)}</span>`);
  return html`<div class="dots__row dots__row--axis"><span></span><div class="dots__axis">${ticks.join("")}</div></div>`;
}

/**
 * One row per detector: the share of AI clips it called AI (dot) and of real clips (ring).
 * The lead row also carries both numbers, on the outer side of each mark.
 */
function outsideRows(check: OutsideCheck): string {
  const { generated: nAi, real: nReal } = check.n;
  return check.detectors
    .map((d) => {
      const lead = d.key === "rhythm";
      const ai = d.generated / nAi;
      const real = d.real / nReal;
      const tip = `${d.label} called ${pct(ai)} of the AI clips AI (${count(d.generated, nAi)}) and ${pct(real)} of the real clips (${count(d.real, nReal)})`;
      const side = (share: number, outer: boolean) =>
        html`<span class="dots__value dots__value--${outer ? "after" : "before"}" style="left:${along(share)}">${pct(share)}</span>`;
      return html`
        <div class="dots__row${lead ? " is-lead" : ""}">
          <span class="dots__label">${d.label}</span>
          <div class="dots__track">
            <span class="dots__span" style="left:${along(Math.min(ai, real))};right:calc(100% - ${along(Math.max(ai, real))})"></span>
            ${mark("ring", along(real), tip)}
            ${mark("solid", along(ai), tip)}
            ${lead ? side(ai, ai >= real) + side(real, real > ai) : ""}
          </div>
        </div>`;
    })
    .join("");
}

function countRow(label: string, k: number, n: number, kind: "ai" | "real"): string {
  return html`
    <div class="meter meter--${kind}">
      <span class="meter__label">${label}</span>
      <span class="meter__track"><span class="meter__bar" style="width:${along(k / n)}"></span></span>
      <span class="meter__figure">${count(k, n)}</span>
    </div>`;
}

/** The rhythm detector by generator, most caught first, above its rate on real clips. */
function caughtRows(check: OutsideCheck): string {
  const rhythm = check.detectors.find((d) => d.key === "rhythm")!;
  const rows = [...check.generators]
    .sort((a, b) => b.called.rhythm / b.n - a.called.rhythm / a.n || a.name.localeCompare(b.name))
    .map((g) => countRow(g.name, g.called.rhythm, g.n, "ai"));
  return rows.join("") + countRow("Real clips", rhythm.real, check.n.real, "real");
}

function outsideTables(check: OutsideCheck): string {
  const { generated: nAi, real: nReal } = check.n;
  const cell = (k: number, n: number) => `${count(k, n)} (${pct(k / n)})`;
  const byDetector = check.detectors.map(
    (d) => html`<tr><th scope="row">${d.label}</th><td>${cell(d.generated, nAi)}</td><td>${cell(d.real, nReal)}</td></tr>`,
  );
  const byGenerator = check.generators.map(
    (g) => html`<tr><th scope="row">${g.name}</th>${check.detectors.map((d) => html`<td>${count(g.called[d.key], g.n)}</td>`).join("")}</tr>`,
  );
  return html`
    <details class="results__table">
      <summary>Show these as tables</summary>
      <table>
        <caption>Clips each detector called AI</caption>
        <thead><tr><th scope="col">Detector</th><th scope="col">AI clips</th><th scope="col">Real clips</th></tr></thead>
        <tbody>${byDetector.join("")}</tbody>
      </table>
      <div class="results__scroll">
        <table>
          <caption>AI clips each detector called AI, by generator</caption>
          <thead><tr><th scope="col">Generator</th>${check.detectors.map((d) => html`<th scope="col">${d.label}</th>`).join("")}</tr></thead>
          <tbody>${byGenerator.join("")}</tbody>
        </table>
      </div>
    </details>`;
}

function outside(): string {
  if (!outsideCheck) {
    return html`
      <h2 class="results__heading">The outside check</h2>
      <p class="results__text">
        127 clips from six commercial generators (Sora, Kling, Luma, Pika, PixVerse and Runway), collected by the
        Netherlands Forensic Institute, plus 31 real clips from Pexels. None of them touched training. They get
        scored once, by the frozen detectors, and the result goes here whatever it is.
      </p>
      <p class="results__pending">Not scored yet.</p>`;
  }
  const check = outsideCheck;
  const { generated: nAi, real: nReal } = check.n;
  const rhythm = check.detectors.find((d) => d.key === "rhythm")!;
  const face = check.detectors.find((d) => d.key === "face")!;
  return html`
    <h2 class="results__heading" tabindex="-1">The outside check</h2>
    <p class="results__text">
      ${nAi} clips made by six commercial generators (Sora, Kling, Luma, Pika, PixVerse and Runway) and collected by
      the Netherlands Forensic Institute, plus ${nReal} real clips from Pexels. None of these generators were used in
      training. The six detectors from the main test scored every clip once, unchanged, on its first 4 seconds.
    </p>
    <figure class="dots dots--detectors dots--shares">
      <figcaption class="dots__legend">
        <span><span class="dot dot--solid"></span>AI clips it called AI</span>
        <span><span class="dot dot--ring"></span>Real clips it called AI</span>
      </figcaption>
      ${outsideRows(check)}
      ${shareAxis()}
    </figure>
    <p class="results__text">
      A detector that works puts the dot far right and the ring far left. The face detector, built on the pulse
      measurements, called ${pct(face.generated / nAi)} of the AI clips AI and ${pct(face.real / nReal)} of the real
      ones too. CLIP called nearly everything AI. Only the rhythm detector left a real gap:
      ${pct(rhythm.generated / nAi)} of the AI clips against ${pct(rhythm.real / nReal)} of the real ones.
    </p>
    <h3 class="results__subheading">What the rhythm detector caught</h3>
    <p class="results__text">AI clips it called AI, by the generator that made them, and the real clips it called AI.</p>
    <div class="meters meters--counts">${caughtRows(check)}</div>
    <p class="results__text">
      It caught most of the clips from Pika, Runway, Sora and PixVerse. On Kling and Luma it called clips AI only a
      little more often than it did real ones.
    </p>
    <p class="results__text">
      As in the main test, the AI faces passed the pulse check almost as often as the real ones:
      ${count(check.q1_pass.generated, nAi)}, against ${count(check.q1_pass.real, nReal)}. With ${nAi + nReal}
      clips, this is a demonstration, not a benchmark. It lines up with the main test, though: there the rhythm detector
      called ${pct(data.part2.detectors.find((d: Detector) => d.key === "rhythm")!.dfd_reals_flagged.share)} of new
      real videos AI, and here ${pct(rhythm.real / nReal)}.
    </p>
    ${outsideTables(check)}`;
}

/** Hover or tap a marker to read its value. */
function tooltips(root: HTMLElement): void {
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.append(tip);
  const show = (target: HTMLElement) => {
    tip.textContent = target.dataset.tip!;
    tip.hidden = false;
    const r = target.getBoundingClientRect();
    const w = tip.offsetWidth;
    tip.style.left = `${Math.min(innerWidth - w - 8, Math.max(8, r.left + r.width / 2 - w / 2))}px`;
    tip.style.top = `${r.top - tip.offsetHeight - 10}px`;
  };
  root.addEventListener("pointerover", (e) => {
    const t = (e.target as HTMLElement).closest<HTMLElement>("[data-tip]");
    if (t) show(t);
  });
  root.addEventListener("pointerout", (e) => {
    if ((e.target as HTMLElement).closest("[data-tip]")) tip.hidden = true;
  });
  window.addEventListener("scroll", () => (tip.hidden = true), { passive: true });
}

export function results(root: HTMLElement): void {
  const panels = new Map([...root.querySelectorAll<HTMLElement>("[data-panel]")].map((p) => [p.dataset.panel!, p]));
  panels.get("swaps")!.innerHTML = part1();
  panels.get("generated")!.innerHTML = part2();
  panels.get("outside")!.innerHTML = outside();

  const parts = new PillTabs(root.querySelector<HTMLElement>("[data-parts]")!);
  const names = [...panels.keys()];
  const show = (name: string, animate = true) => {
    parts.select(names.indexOf(name), animate);
    panels.forEach((p, key) => (p.hidden = key !== name));
  };
  parts.items.forEach((item, i) => item.addEventListener("click", () => show(names[i])));
  show("generated", false);
  tooltips(root);

  const list = root.querySelector<HTMLElement>("[data-generators]")!;
  const found = root.querySelector<HTMLElement>("[data-found]")!;
  new SearchExpand(root.querySelector<HTMLElement>("[data-search]")!, (query) => {
    const q = query.toLowerCase();
    let shown = 0;
    list.querySelectorAll<HTMLElement>(".generator").forEach((li) => {
      const match = !q || li.dataset.name!.includes(q);
      li.hidden = !match;
      if (match) shown++;
    });
    const outsider = outsideCheck?.generators.find((g) => {
      const name = g.name.toLowerCase();
      return q.length > 1 && (name.startsWith(q) || q.startsWith(name));
    });
    if (outsider) {
      const link = document.createElement("button");
      link.type = "button";
      link.className = "text-button";
      link.textContent = "See the outside check";
      link.addEventListener("click", () => {
        show("outside");
        const panel = panels.get("outside")!;
        panel.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
        panel.querySelector<HTMLElement>(".results__heading")?.focus({ preventScroll: true });
      });
      found.replaceChildren(
        `${outsider.name} wasn't used in training. It was in the outside check, where the rhythm detector called ` +
          `${outsider.called.rhythm} of its ${outsider.n} clips AI. `,
        link,
      );
    } else {
      found.textContent = q && !shown ? `No generator called "${query}" was tested here.` : "";
    }
  });
}
