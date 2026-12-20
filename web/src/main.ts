import "@fontsource-variable/archivo/wdth.css";
import "@fontsource-variable/newsreader/opsz.css";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/layout.css";
import "./styles/components.css";
import "./styles/views.css";

import { inject } from "@vercel/analytics";
import { explainers } from "./ui/explain";
import { PillTabs } from "./ui/tabs";
import { game } from "./views/game";
import { live } from "./views/live";
import { results } from "./views/results";

inject();

const VIEWS = ["live", "game", "how", "results"] as const;
type View = (typeof VIEWS)[number];

const nav = new PillTabs(document.querySelector<HTMLElement>("[data-nav]")!);
const sections = new Map(VIEWS.map((v) => [v, document.querySelector<HTMLElement>(`[data-view="${v}"]`)!]));
const liveView = live(sections.get("live")!, document.querySelector(".wordmark__dot")!);
const gameView = game(sections.get("game")!);
results(sections.get("results")!);
explainers();

let current: View | null = null;

function show(view: View, animate: boolean): void {
  if (view === current) return;
  if (current === "live") liveView.leave();
  if (current === "game") gameView.leave();
  for (const [name, el] of sections) el.hidden = name !== view;
  nav.select(VIEWS.indexOf(view), animate);
  if (view === "game") gameView.enter();
  if (current !== null) window.scrollTo({ top: 0 });
  current = view;
  document.title = {
    live: "Pulse check: can a camera find your heartbeat?",
    game: "Real or AI? | Pulse check",
    how: "How it works | Pulse check",
    results: "Results | Pulse check",
  }[view];
}

function route(animate = true): void {
  const name = location.hash.slice(1);
  show((VIEWS as readonly string[]).includes(name) ? (name as View) : "live", animate);
}

window.addEventListener("hashchange", () => route());
route(false);
