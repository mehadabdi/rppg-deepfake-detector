# Pulse check: the website

The site for this project: a live webcam demo that tries to find your heartbeat, a real-or-AI game, and the results
of Parts 1 and 2.

Everything runs in the visitor's browser; no video is uploaded anywhere. The pulse code in `src/pulse/` is a
TypeScript port of the Python pipeline in `rppg/`: the same YuNet face detector and tracker, the same seven skin
regions, POS, the same order-3 Butterworth filter and the same spectrum. The tests check the port against numbers
the Python code produces (`scripts/make_test_fixtures.py`), so the two can't drift apart without a test failing.

## Running it

    cd web
    npm install
    npm run dev        # http://localhost:5173
    npm test
    npm run build      # the static site, in dist/

The camera only works on https or localhost.

## Layout

- `src/pulse/`: face detection (in a worker), tracking, skin regions, POS, filtering, the spectrum, and the rule
  for when a beat counts as found (`gate.ts`)
- `src/ui/`: the interactions (tab glide, squash toggle, magnetic button, button-to-progress, hold to confirm,
  skeleton handoff, origin-aware explainers, search expand, velocity tilt, liquid heart) and the canvas charts
- `src/motion/`: one spring and one animation loop shared by everything that moves
- `src/views/`: the four sections
- `scripts/`: `yunet_any_size.py` makes the copy of the model the browser loads, `export_results.py` writes the
  numbers on the Results page, `make_game_clips.py` cuts the game's clips from the outside check and writes their
  detector scores, `make_test_fixtures.py` writes the test fixtures. Run them from the repo root.

The game's clips in `public/clips/` are made by `make_game_clips.py` from `data/external/`. Where they come from and
their licenses are in `public/clips/README.md`.
