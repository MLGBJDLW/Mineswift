"""Play only pixel-certified cells on Caldera with its original zoom control visible."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from ms.board import Board, COVERED, FLAG, UNREADABLE, Unreadable
from ms.desktop_grid import DesktopReader
from ms.rule_prior import masked_move
from ms.web_vision import GridLayout


def run(checkout):
    root = checkout.resolve()

    def serve(route):
        url = urlsplit(route.request.url)
        path = (root / url.path.lstrip("/")).resolve()
        if (
            url.hostname == "caldera.test"
            and path.is_relative_to(root)
            and path.is_file()
        ):
            route.fulfill(path=str(path))
        else:
            route.abort()

    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(
            viewport={"width": 1280, "height": 960},
            reduced_motion="reduce",
            service_workers="block",
        )
        page.route("**/*", serve)
        page.goto("http://caldera.test/index.html")
        page.locator("#board .cell").first.wait_for()
        for seed in range(736000, 736008):
            clip = page.evaluate(
                """async seed=>{
                const {Engine}=await import('./src/engine.js'), {Renderer}=await import('./src/render.js');
                const root=document.documentElement,board=document.querySelector('#board');
                const e=new Engine({width:12,height:10,mines:27,seed}),view=new Renderer(board);
                view.build(e);
                const apply=a=>view.apply(a,{animate:false});
                apply(e.reveal(54));
                const gap=parseFloat(getComputedStyle(board).columnGap);
                root.style.setProperty('--cell-size',(24-gap)+'px');
                await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
                window.publicAction=([kind,i])=>{
                    apply(kind==='open'?e.reveal(i):e.toggleFlag(i));
                    return {status:e.status,opened:e.revealedCount};
                };
                const a=view.cells[0].getBoundingClientRect();
                return {x:Math.round(a.x-gap/2),y:Math.round(a.y-gap/2),width:288,height:240};
            }""",
                seed,
            )
            board_shape = (10, 12)
            layout = GridLayout((0, 0, 288, 240), *board_shape)
            reader = None
            trusted = np.zeros(board_shape, bool)
            count = opens = flags = 0
            status = "playing"
            while status == "playing" and count < 120:
                with Image.open(
                    BytesIO(page.screenshot(clip=clip, animations="disabled"))
                ) as im:
                    pixels = np.array(im.convert("RGB"))
                try:
                    if reader is None:
                        reader = DesktopReader(
                            pixels, board_shape, None, 27, partial=True
                        )
                    frame = reader.decode(pixels, layout)
                except Unreadable:
                    status = "unreadable"
                    break
                if frame.board is None:
                    status = frame.status
                    break
                cells = frame.board.cells.copy()
                cells[cells == FLAG] = COVERED
                cells[trusted] = FLAG
                move = masked_move(
                    Board(*board_shape, cells, 27 - int(trusted.sum())),
                    targets=frame.board.cells == COVERED,
                )
                if move is None:
                    status = "paused"
                    break
                r, c = move.cells[0]
                assert frame.board.cells[r, c] != UNREADABLE
                reply = page.evaluate(
                    "args=>window.publicAction(args)", [move.kind, int(r * 12 + c)]
                )
                count += 1
                if move.kind == "flag":
                    trusted[r, c] = True
                    flags += 1
                else:
                    opens += 1
                status = reply["status"]
            results.append(
                dict(seed=seed, actions=count, opens=opens, flags=flags, status=status)
            )
            if status == "lost":
                raise AssertionError(f"certified action lost seed {seed}")
        browser.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.checkout)
    Path("reports/deep_caldera_play.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(result)
