"""Independent renderer for testing only. Read a pinned local Caldera checkout."""
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


REVISION = "902e5142a2f56f711572deefd4877b2756a26b78"


def cover_probe(frames):
    """Does the live foreground extractor see a marking on known unmarked faces?"""
    from ms.board import COVERED
    from ms.tile_vision import observe

    result = {}
    for pixels, cells, _, info in frames:
        pitch = info["pitch"]
        stats = result.setdefault(str(pitch), {"covered": 0, "plain_at_10pct": 0, "plain_at_20pct": 0})
        tiles = pixels.reshape(cells.shape[0], pitch, cells.shape[1], pitch, 3).swapaxes(1, 2)
        for tile in tiles[cells == COVERED]:
            stats["covered"] += 1
            for pct in (10, 20):
                pad = max(1, round(pct*pitch/100))
                _, mark = observe(tile[pad:-pad, pad:-pad])
                stats[f"plain_at_{pct}pct"] += mark is None
    return result


def screens(root, seed, *, diagnostic_css=""):
    root = Path(root).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Use the Caldera checkout at {REVISION}")

    def serve(route):
        url = urlsplit(route.request.url)
        path = (root / url.path.lstrip("/")).resolve()
        if url.hostname == "caldera.test" and path.is_relative_to(root) and path.is_file():
            route.fulfill(path=str(path))
        else:
            route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 960}, reduced_motion="reduce",
                                service_workers="block")
        page.route("**/*", serve)
        page.goto("http://caldera.test/index.html")
        page.locator('#board .cell').first.wait_for()
        if diagnostic_css:
            page.add_style_tag(content=diagnostic_css)
        for k in range(2):
            for skin in ("caldera", "dark", "slate", "classic"):
                for pitch in (16, 24, 32):
                    meta = page.evaluate("""async ([seed, skin, pitch]) => {
                      const {Engine} = await import('./src/engine.js');
                      const {Renderer} = await import('./src/render.js');
                      const {isMine} = await import('./src/board.js');
                      const root = document.documentElement;
                      root.dataset.theme = skin;
                      const board = document.querySelector('#board');
                      const e = new Engine({width:12,height:10,mines:27,seed});
                      const view = new Renderer(board);
                      view.build(e);
                      const draw = action => view.apply(action, {animate:false});
                      draw(e.reveal(54));
                      for (let i=0; i<e.totalCells && e.revealedCount<42; ++i)
                        if (!isMine(e.state,i)) draw(e.reveal(i));
                      for (let i=e.totalCells-1; i>=0 && e.flagCount<2; --i)
                        if (isMine(e.state,i)) draw(e.toggleFlag(i));
                      if (e.status !== 'playing') throw Error('expected a live board');
                      const gap = parseFloat(getComputedStyle(board).columnGap);
                      root.style.setProperty('--cell-size',(pitch-gap)+'px');
                      await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
                      const a=view.cells[0].getBoundingClientRect(), b=view.cells[1].getBoundingClientRect();
                      if (Math.abs(b.x-a.x-pitch)>.01) throw Error('unexpected raster pitch');
                      const labels=view.cells.map(c=>({hidden:-1,flagged:-2,revealed:Number(c.textContent)}
                        [c.dataset.state]));
                      return {labels,clip:{x:Math.round(a.x-gap/2),y:Math.round(a.y-gap/2),
                        width:pitch*e.width,height:pitch*e.height}};
                    }""", [seed+k, skin, pitch])
                    with Image.open(BytesIO(page.screenshot(clip=meta["clip"], animations="disabled"))) as im:
                        pixels = np.array(im.convert("RGB"))
                    cells = np.array(meta["labels"], np.int8).reshape(10, 12)
                    yield pixels, cells, 27, dict(font="Caldera monospace", skin=skin, pitch=pitch,
                                                  layout_seed=seed+k, chrome=browser.version)
        browser.close()
