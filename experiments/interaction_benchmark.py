"""Play seeded expert boards via real Chrome mouse input against a local rendered grid."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright


PAGE = """<style>
#board {display:grid;grid-template-columns:repeat(30,20px)}
.square {width:20px;height:20px;background:#bbb;text-align:center}
.blank {box-shadow:inset 1px 1px white,inset -1px -1px #666}
</style>
<div id="game"><span id="face" class="facesmile">☺</span>
<i id="mines_hundreds" class="time0">0</i><i id="mines_tens" class="time9">9</i><i id="mines_ones" class="time9">9</i>
<div id="board"></div></div>
<script>
const board = document.querySelector('#board');
const tiles = Array.from({length:480}, (_, i) => {
    const e = document.createElement('div');
    e.className = 'square blank';
    e.id = (Math.floor(i/30)+1)+'_'+(i%30+1);
    board.append(e);
    return e;
});
let queue = Promise.resolve(), chord = false;
function input(kind, tile) {
    const i = tiles.indexOf(tile);
    if (i < 0) return;
    queue = queue.then(() => publicInput(kind, i)).then(({diff,remaining,status}) => {
        for (const [n,v] of diff) {
            tiles[n].className = 'square '+(v === -2 ? 'bombflagged' : 'open'+v);
            tiles[n].textContent = v === -2 ? '⚑' : v || '';
        }
        [...document.querySelectorAll('#game i')].forEach((e,k) => {
            const d = String(remaining).padStart(3,'0')[k];
            e.className = 'time'+d; e.textContent = d;
        });
        document.querySelector('#face').className = {playing:'facesmile',won:'facewin',lost:'facedead'}[status];
    });
}
board.oncontextmenu = e => e.preventDefault();
board.onmousedown = e => {
    if (e.buttons === 3) { chord = true; input('chord',e.target); }
};
board.onmouseup = e => {
    if (chord) { if (!e.buttons) chord = false; }
    else input(e.button === 2 ? 'right' : 'left',e.target);
};
</script>"""


def run(browser, seed):
    from ms.engine import EXPERT, Minefield
    from ms.play_web import load_policy, play
    from ms.web_browser import discover
    from ms.web_chrome import settled

    field = Minefield(EXPERT, np.random.default_rng(seed))
    metrics = dict(inputs=0, certain_errors=0, waves=0, skipped=0, full_validations=0)
    guessing = False

    def emit(name, **data):
        nonlocal guessing
        if name == "decision":
            guessing = data["action"] == "guess"
        if "wave_sent" in data:
            metrics["waves"] += 1
            metrics["skipped"] += data["wave_skipped"]

    def apply(kind, i):
        old = field.visible.copy()
        metrics["inputs"] += 1
        if kind == "right":
            metrics["certain_errors"] += int(not field.mines[i])
            field.flag(i)
        else:
            result = (field.chord if kind == "chord" else field.click)(i)
            metrics["certain_errors"] += int(result == "boom" and not guessing)
        changed = np.flatnonzero(old != field.visible)
        return dict(diff=[[int(j), int(field.visible[j])] for j in changed],
                    remaining=field.mines_left_counter(),
                    status="lost" if field.exploded else "won" if field.won else "playing")

    page = browser.new_page()
    try:
        page.expose_function("publicInput", apply)
        page.route("http://expert.test/", lambda route: route.fulfill(content_type="text/html", body=PAGE))
        page.goto("http://expert.test/")
        port = discover(lambda: [page], 0, 99)
        frame = settled(port)
        policy = load_policy(seed)
        # Every call of the full DOM reader/preflight uses GRID. Count both
        # read() and the atomic pre-input verification in either player version.
        from ms.web_browser import GRID
        for method in ("evaluate", "evaluate_handle"):
            original = getattr(port.root, method)
            def count(script, *args, original=original, **kwargs):
                metrics["full_validations"] += int(script == GRID)
                return original(script, *args, **kwargs)
            setattr(port.root, method, count)
        start = perf_counter()
        status, counts = play(port, policy, frame, seed, emit, hybrid=True, adapt_to_latency=True)
        seconds = perf_counter() - start
        if metrics["certain_errors"] or not (field.won or field.exploded):
            raise AssertionError((seed, status, metrics))
        return dict(seed=seed, seconds=round(seconds, 3), status=status, guesses=counts["model"], **metrics)
    finally:
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seed", type=int, default=6_600_000)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.player_root.resolve()))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        rows = []
        for seed in range(args.seed, args.seed + args.games):
            result = run(browser, seed)
            rows.append(result)
            print(result, flush=True)
        args.out.write_text(json.dumps(dict(chrome=browser.version, games=rows), indent=2)+"\n", encoding="utf8")
        browser.close()
