"""Capture independent games with their own styles, glyphs, rules and legal moves."""
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import subprocess
from threading import Thread
from urllib.request import urlopen

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


GAMES = {
    "minimal": ("Hoangnguyenhuu12/Minesweeper-Game", "5d481f2972763b677a3844cfe05beafb1f027010", 34),
    "butler": ("michaelbutler/minesweeper", "7ea40f528657005c7c0e6c6f8001cd2aa75df505", 24),
}
FONT_ROOT = "https://fonts.gstatic.com/s/courierprime/v11/"
REGULAR = FONT_ROOT + "u-450q2lgwslOqpF_6gQ8kELWwY.ttf"
BOLD = FONT_ROOT + "u-4k0q2lgwslOqpF_6gQ8kELY7pMf-c.ttf"
JQUERY = "https://ajax.googleapis.com/ajax/libs/jquery/1.7.2/jquery.min.js"
ASSETS = {
    REGULAR: "b03b41606b4469bd908aaa83146ba19d34cbeab1ce11fac0074d0d8fe9eba6cc",
    BOLD: "79d4be90ecb99d03ca5474a4e688e2fb45abcd4a9c348164c3aa9166c67cd53b",
    JQUERY: "47b68dce8cb6805ad5b3ea4d27af92a241f4e29a5c12a274c852e4346a0500b4",
}


class StaticFiles(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def screens(game, checkout, seed):
    repo, rev, native = GAMES[game]
    checkout = Path(checkout).resolve()
    if subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() != rev:
        raise ValueError(f"Expected {repo} at {rev}")
    assets = {}
    for url in ((REGULAR, BOLD) if game == "minimal" else (JQUERY,)):
        with urlopen(url, timeout=30) as response:
            assets[url] = response.read()
        if sha256(assets[url]).hexdigest() != ASSETS[url]:
            raise ValueError(f"Game dependency changed: {url}")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(StaticFiles, directory=str(checkout)))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            for pitch in ((16, 24, 34) if game == "minimal" else (16, 24, 32)):
                page = browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=pitch/native)
                for url in assets:
                    page.route(url, lambda route: route.fulfill(body=assets[route.request.url],
                               headers={"Access-Control-Allow-Origin": "*"},
                               content_type="text/javascript" if game == "butler" else "font/ttf"))
                css = "".join(f"@font-face{{font-family:'Courier Prime';font-weight:{weight};src:url('{url}')}}"
                              for weight, url in ((400, REGULAR), (700, BOLD)))
                page.route("https://fonts.googleapis.com/**", lambda route: route.fulfill(body=css, content_type="text/css"))
                for k in range(4):
                    page.goto(f"http://127.0.0.1:{server.server_port}/index.html")
                    page.locator(".cell").first.wait_for()
                    page.evaluate("""s => { Math.random = () =>
                        ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296) }""", seed+k)
                    flags = 2 * (k % 2)
                    if game == "minimal":
                        page.evaluate("""flags => {
                          handleReveal(4,4);
                          for (let i=0;i<81 && revealed.flat().filter(Boolean).length<30;++i)
                            if(!isMine(i/9|0,i%9)) handleReveal(i/9|0,i%9);
                          for(const i of [...mineSet].slice(0,flags)) handleFlag(i/9|0,i%9);
                          if(gameState!=='running') throw Error('expected active game');
                        }""", flags)
                    else:
                        page.evaluate("""() => minesweeper.handleLeftClick(minesweeper.getJqueryObject(4,4))""")
                        page.wait_for_selector(".cell.number")
                        for _ in range(30):
                            pos = page.evaluate("""() => {
                              if(!minesweeper.running) throw Error('expected active game');
                              if(document.querySelectorAll('.cell.number,.cell.open').length>=30) return null;
                              const c = minesweeper.grid.flat().find(t=>!t.mine && t.state==='unknown');
                              return [c.x,c.y];
                            }""")
                            if pos is None:
                                break
                            page.evaluate("([x,y])=>minesweeper.handleLeftClick(minesweeper.getJqueryObject(x,y))", pos)
                            page.wait_for_function("([x,y])=>minesweeper.grid[y][x].state!=='unknown'", arg=pos)
                        page.evaluate("""n => minesweeper.grid.flat().filter(t=>t.mine).slice(0,n)
                            .forEach(t=>minesweeper.handleRightClick(minesweeper.getJqueryObject(t.x,t.y)))""", flags)
                        if flags:
                            # The original jQuery UI theme fetches its sprite sheet
                            # only on first use. A red tile can paint before the flag.
                            page.evaluate(r"""async () => {
                              const url=getComputedStyle(document.querySelector('.cell.flagged')).backgroundImage;
                              const sprite=new Image();
                              sprite.src=url.match(/^url\(["']?(.*?)["']?\)$/)[1];
                              await sprite.decode();
                              await new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)));
                            }""")
                    for skin in (("dark", "light") if game == "minimal" else ("classic",)):
                        if game == "minimal":
                            page.evaluate("skin=>applyTheme(skin)", skin)
                            page.evaluate("()=>document.fonts.ready")
                            if not page.evaluate("""()=>document.fonts.check("700 14px 'Courier Prime'")"""):
                                raise RuntimeError("Original game font unavailable")
                        meta = page.evaluate("""native => {
                            const a=Array.from(document.querySelectorAll('.cell'));
                            const box=a[0].getBoundingClientRect(), b=a[1].getBoundingClientRect();
                            const below=a[9].getBoundingClientRect(), gap=native-box.width;
                            if(a.length!==81 || Math.abs(b.x-box.x-native)>.02 ||
                               Math.abs(below.y-box.y-native)>.02) throw Error('unexpected grid');
                            return {labels:a.map(t=>t.matches('.flagged')?-2:t.matches('.number,.open')?
                              Number(t.textContent):-1),clip:{x:Math.round(box.x-gap/2),y:Math.round(box.y-gap/2),
                              width:native*9,height:native*9}};
                        }""", native)
                        with Image.open(BytesIO(page.screenshot(clip=meta["clip"], animations="disabled"))) as im:
                            pixels = np.array(im.convert("RGB"))
                        cells = np.array(meta["labels"], np.int8).reshape(9, 9)
                        if pixels.shape[:2] != (pitch*9, pitch*9) or (cells == -2).sum() != flags or not (cells > 0).any():
                            raise ValueError("Invalid capture or label alignment")
                        yield pixels, cells, 10, dict(skin=game+"-"+skin, pitch=pitch, layout_seed=seed+k,
                                                      chrome=browser.version, revision=rev)
                page.close()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
