"""Exercise desktop pixel readback against actual right clicks and an independent browser counter."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from ms.board import FLAG, Unreadable
from ms.desktop_grid import DesktopGame, DesktopReader
from ms.perception import Calibration
from ms.solver import Solver
from ms.web_vision import GridLayout


def verify(checkout):
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != "5d481f2972763b677a3844cfe05beafb1f027010":
        raise ValueError("unexpected game revision")
    cases = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for seed in range(4):
            page = browser.new_page(viewport={"width": 900, "height": 800})
            page.route("https://**/*", lambda route: route.abort())
            page.add_init_script(
                f"let s={750000 + seed}; Math.random=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);"
            )
            page.goto((checkout / "index.html").resolve().as_uri())
            cells = page.locator("#board .cell")
            a, b = cells.nth(0).bounding_box(), cells.nth(1).bounding_box()
            pitch = b["x"] - a["x"]
            clip = dict(
                x=round(a["x"] - (pitch - a["width"]) / 2),
                y=round(a["y"] - (pitch - a["height"]) / 2),
                width=round(9 * pitch),
                height=round(9 * pitch),
            )

            def capture():
                with Image.open(
                    BytesIO(page.screenshot(clip=clip, animations="disabled"))
                ) as im:
                    return np.array(im.convert("RGB"))

            pixels = capture()
            reader = DesktopReader(
                pixels,
                (9, 9),
                (0, 0),
                10,
                calibration=Calibration(9, 9, 0, 0, pitch, pitch),
            )
            port = DesktopGame.__new__(DesktopGame)
            port.reader, port.page, port.title = reader, page, "Minimal"
            port.counter_selector = "#mines-left"
            port.capture = capture
            port.layout = GridLayout(
                (
                    clip["x"],
                    clip["y"],
                    clip["x"] + clip["width"],
                    clip["y"] + clip["height"],
                ),
                9,
                9,
            )

            def press(point, button):
                page.mouse.click(*point, button=button)
                page.mouse.move(5, 5)

            port.press = press
            cells.nth(30).click()
            page.mouse.move(5, 5)
            page.wait_for_timeout(180)
            before = port.read()
            nums, stats = {}, {}
            Solver(max_nodes=None).measure(
                before.board, stats, mine_counts=nums, exact_only=True
            )
            proved = [c for c, v in nums.items() if v == stats["solutions"]]
            if not proved:
                cases.append(dict(seed=seed, proved=0))
                page.close()
                continue
            for parity in (0, 1):
                target = next((c for c in proved if sum(c) % 2 == parity), None)
                if target is None:
                    continue
                old = port.independent_counter()
                port.click(before, target, "right")
                page.wait_for_timeout(200)
                try:
                    port.read()
                except Unreadable:
                    pass
                after = port.read()
                if (
                    after.board.cells[target] != FLAG
                    or port.independent_counter() != old - 1
                    or not reader.session_flags[parity]
                ):
                    raise AssertionError(
                        (seed, target, "independent flag confirmation failed")
                    )
                cases.append(
                    dict(
                        seed=seed,
                        cell=target,
                        parity=parity,
                        old=old,
                        new=port.independent_counter(),
                        session_templates=len(reader.session_flags[parity]),
                    )
                )
                before = after
            page.close()
        browser.close()
    if {c["parity"] for c in cases if "parity" in c} != {0, 1}:
        raise AssertionError("both checkerboard parities must be exercised")
    return dict(game_revision=revision, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkout", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.checkout)
    Path("reports/deep_live_flags.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(result)
