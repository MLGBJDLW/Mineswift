// Read only the rendered cell states. Never consult the game's board object.
(root, options) => {
    const classic = root.id === "game" && root.querySelector(".square");
    const online = root.id === "game" && root.querySelector("#CellsBlock .cell");
    const rect = e => {
        const b = e.getBoundingClientRect();
        return [b.left, b.top, b.right, b.bottom];
    };
    const visible = e => e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true});
    const rendered = e => {
        const b = e.getBoundingClientRect();
        return b.width > 0 && b.height > 0 && visible(e);
    };
    const normalize = raw => {
        const s = raw.normalize("NFKC").replace(/[\uFE0E\uFE0F\u20E3]/g, "").trim().toLowerCase();
        if (/^[零一二三四五六七八]$/.test(s)) return String("零一二三四五六七八".indexOf(s));
        if (/^[٠-٨]$/.test(s)) return String(s.charCodeAt(0)-0x660);
        const hit = /^(?:number |open |revealed |数字\s*)?([0-8])(?: (?:adjacent )?mines?|\s*颗?地?雷)?$/.exec(s);
        return hit ? hit[1] : s;
    };
    const text = e => normalize(e?.innerText || e?.getAttribute("aria-label") || "");
    const pseudoText = e => {
        const glyphs = [];
        for (const where of ["::before","::after"]) {
            const style = getComputedStyle(e,where);
            if (style.display==="none" || style.visibility!=="visible" || Number(style.opacity)===0) continue;
            const m = /^"([^"]+)"$/.exec(style.content);
            if (m && m[1].trim()) glyphs.push(normalize(m[1]));
        }
        return glyphs.length === 1 ? glyphs[0] : "";
    };
    const generic = !classic && !online && !root.matches('[role="grid"]');
    const appearance = e => {
        const s = getComputedStyle(e);
        return JSON.stringify([s.backgroundImage,s.backgroundPosition,s.backgroundSize,s.backgroundColor,
                               s.borderStyle,s.borderColor,getComputedStyle(e,"::before").content,
                               getComputedStyle(e,"::after").content]);
    };
    if (!root.isConnected || !rendered(root)) throw Error("棋盘已隐藏或替换");
    const ordered = [];
    for (const e of generic ? root.children : root.querySelectorAll(classic ? ".square" : online ? "#CellsBlock .cell" : '[role="gridcell"]')) {
        const b = rect(e);
        if (b[2] > b[0] && b[3] > b[1] && visible(e)) ordered.push({e,b});
    }
    if (!ordered.length || ordered.length > 10000) throw Error("未找到完整棋盘");
    ordered.sort((a,b) => a.b[1]-b.b[1] || a.b[0]-b.b[0]);
    const [x,y,r,b] = ordered[0].b;
    const cols = ordered.filter(t => Math.abs(t.b[1]-y) < 1).length;
    const rows = ordered.length / cols;
    if (cols < 2 || rows < 2 || !Number.isInteger(rows)) throw Error("棋盘行列不齐");
    if (generic && (rows<5 || cols<5 || !ordered.every(t=>t.e.tagName===ordered[0].e.tagName)))
        throw Error("未找到同类型的完整格子矩阵");
    const dx = ordered[1].b[0]-x, dy = ordered[cols].b[1]-y;
    if (dx < 5 || dy < 5 || dx > (r-x)*1.35 || dy > (b-y)*1.35) throw Error("格子间距不一致");
    for (const [name, actual] of [["aria-rowcount", rows], ["aria-colcount", cols]]) {
        if (root.hasAttribute(name) && Number(root.getAttribute(name)) !== actual)
            throw Error("声明的行列数与可见格数不符");
    }
    const values = [];
    const styles = [], openedSprites = [], anchored = new Map();
    let exploded = false;
    for (const [i, {e, b: box}] of ordered.entries()) {
        const row = Math.floor(i/cols), col = i%cols;
        if (Math.abs(box[0]-x-col*dx)>1 || Math.abs(box[1]-y-row*dy)>1 ||
            Math.abs(box[2]-box[0]-(r-x))>1 || Math.abs(box[3]-box[1]-(b-y))>1)
            throw Error("棋盘有缺格、错位或格子尺寸不同");
        if (classic && e.id !== (row+1)+"_"+(col+1)) throw Error("格子坐标不连续");
        if (online && e.id !== "cell_"+col+"_"+row) throw Error("格子坐标不连续");
        // Hit-test every centre, including cells clipped by an iframe or a pop-up.
        const hit = document.elementFromPoint((box[0]+box[2])/2, (box[1]+box[3])/2);
        if (!hit || !e.contains(hit)) throw Error("请让整盘可见，并移开遮挡棋盘的弹窗");
        let value;
        if (classic) {
            const states = [...e.classList].filter(s => /^(blank|bombflagged|bombquestion|open[0-8]|bombdeath|bombrevealed|bombmisflagged)$/.test(s));
            if (states.length === 1) {
                const s = states[0];
                if (s === "blank") value = -1;
                else if (s === "bombflagged") value = -2;
                else if (s === "bombquestion") value = -3;
                else if (s.startsWith("open")) value = Number(s.slice(4));
                else exploded = true;
            }
        } else if (online) {
            const suffixes = [...e.classList].map(s => s.replace(/^[a-z0-9]+_/, ""));
            if (suffixes.includes("closed") && !suffixes.includes("pressed")) {
                if (suffixes.includes("flag") && suffixes.includes("question")) throw Error("旗子与问号状态冲突");
                value = suffixes.includes("flag") ? -2 : suffixes.includes("question") ? -3 : -1;
            }
            else if (suffixes.includes("opened")) {
                const digits = suffixes.filter(s => /^type[0-8]$/.test(s));
                if (digits.length === 1) value = Number(digits[0].slice(4));
            }
        } else {
            let s = text(e);
            const tokens = new Set([...e.classList].map(v=>v.toLowerCase()));
            const has = (...names) => names.some(v => tokens.has(v));
            if (!s && has("open","opened","revealed")) s = pseudoText(e);
            if (/^[0-8]$/.test(s) && has("covered","closed","unopened","flagged","questioned"))
                throw Error("数字与未开格状态冲突");
            if (generic && !s) {
                if (has("flag","flagged")) s = "flag";
                else if (has("question","questioned")) s = "?";
                else if (has("covered","closed","unopened","hidden")) s = "covered";
                else if (has("open","opened","revealed") && !e.childElementCount &&
                         getComputedStyle(e).backgroundImage==="none" &&
                         ["::before","::after"].every(p=>["none","normal",'""'].includes(getComputedStyle(e,p).content)))
                    s = "empty";
            }
            if (/^(covered|closed|hidden|unopened|未开|未翻开)$/.test(s)) value = -1;
            else if (/^(flagged|flag|🚩|⚑|⚐|旗|旗子|已插旗|已标记)$/.test(s)) value = -2;
            else if (/^(\?|？|question|questioned|问号)$/.test(s)) value = -3;
            else if (/^(empty|blank|空白)$/.test(s)) value = 0;
            else if (/^[0-8]$/.test(s)) value = Number(s);
            else if (/^(exploded|exploded mine|💥|踩雷)$/.test(s)) exploded = true;
            if (generic) {
                const style = appearance(e);
                styles[i] = style;
                // A sprite can share semantics only with another visible instance
                // of that sprite. Plain backgrounds are also shared by every digit.
                const sprite = getComputedStyle(e).backgroundImage !== "none";
                openedSprites[i] = sprite && has("open","opened","revealed") && !s;
                if (sprite && value !== undefined) {
                    const prev = anchored.get(style);
                    anchored.set(style, prev === undefined || prev===value ? value : null);
                }
            }
        }
        values.push(value ?? null);
    }
    const face = classic ? root.querySelector("#face") : online ? root.querySelector("#top_area_face") : null;
    let status = "playing";
    if (classic) {
        const states = {facesmile:"playing", facewin:"won", facedead:"lost"};
        status = states[face?.className];
        if (!status) throw Error("表情状态不明确");
    } else if (online) {
        const token = [...(face?.classList ?? [])].find(s => /_top-area-face-(unpressed|win|lose)$/.test(s));
        if (!token || !rendered(face)) throw Error("表情状态不明确");
        status = token.endsWith("-win") ? "won" : token.endsWith("-lose") ? "lost" : "playing";
    } else if (exploded) status = "lost";
    let remaining = null;
    if (status === "playing") {
        if (generic) {
            for (let i=0; i<values.length; ++i) {
                if (values[i] !== null || !openedSprites[i]) continue;
                const value = anchored.get(styles[i]) ?? options.digits?.[styles[i]];
                if (Number.isInteger(value) && value>=0 && value<=8) values[i] = value;
            }
            if (values.includes(null) && options.infer && values.every((v,i)=>v!==null || openedSprites[i]))
                return JSON.stringify({rows,cols,values,unresolved:styles.map((s,i)=>values[i]===null?s:null)});
        }
        if (values.includes(null)) throw Error("棋盘包含无法辨认的格子");
        if (classic || online) {
            const selectors = classic ? ["#mines_hundreds","#mines_tens","#mines_ones"]
                                      : ["#top_area_mines_100","#top_area_mines_10","#top_area_mines_1"];
            const digits = selectors.map(id => {
                const d = root.querySelector(id);
                if (!d || !rendered(d)) throw Error("剩余雷数不可见");
                const m = classic ? /^time([0-9])$/.exec(d.className) : /\b\w+_top-area-num([0-9])\b/.exec(d.className);
                if (!m) throw Error("剩余雷数无法辨认");
                return m[1];
            });
            remaining = Number(digits.join(""));
        } else {
            if (options.mines == null) throw Error("此棋盘需要用 --mines 指定总雷数");
            remaining = options.mines-values.filter(v=>v===-2).length;
            if (values.filter(v=>v<0).length === options.mines) {
                for(let i=0;i<values.length;++i) {
                    if(values[i]<0) continue;
                    let adjacent=0;
                    const y=Math.floor(i/cols),x=i%cols;
                    if(options.wrapped && Math.min(rows,cols)<3) throw Error("环绕棋盘过小");
                    for(let dy=-1;dy<=1;++dy) for(let dx=-1;dx<=1;++dx) {
                        if (dy===0 && dx===0) continue;
                        if (options.rules==="orthogonal" && dy!==0 && dx!==0) continue;
                        const r=options.wrapped ? (y+dy+rows)%rows : y+dy;
                        const c=options.wrapped ? (x+dx+cols)%cols : x+dx;
                        if (r>=0 && r<rows && c>=0 && c<cols) adjacent+=Number(values[r*cols+c]<0);
                    }
                    if(adjacent!==values[i]) throw Error("终局剩余雷与数字不符");
                }
                status = "won";
            }
        }
        if (remaining > values.filter(v=>v===-1 || v===-3).length) throw Error("雷数超过未开格数");
    }
    const grid = [x,y,ordered.at(-1).b[2],ordered.at(-1).b[3]];
    const snapshot = {rows,cols,grid,status,remaining,values:status==="playing"?values:[]};
    if (options.wave != null || options.target != null) {
        const expected = typeof options.expected === "string" ? JSON.parse(options.expected) : options.expected;
        if (JSON.stringify(snapshot)!==JSON.stringify(expected)) throw Error("决定落子后棋盘发生变化");
        if (options.wave == null) {
            const target = options.target === "restart" ? face : ordered[options.target].e;
            if (options.point && !target.contains(document.elementFromPoint(...options.point))) throw Error("落点被遮挡");
            return target;
        }
        const signature = e => generic ? JSON.stringify([text(e),e.className,appearance(e)]) :
                                  classic || online ? e.className : text(e);
        const signatures = ordered.map(({e}) => signature(e));
        const indicators = face ? [...root.querySelectorAll(classic ? "#face,#mines_hundreds,#mines_tens,#mines_ones" :
            "#top_area_face,#top_area_mines_100,#top_area_mines_10,#top_area_mines_1")] : [];
        const indicatorStates = indicators.map(e => e.className);
        function unchanged(i) {
            const {e, b} = ordered[i];
            if (!root.contains(e) || signature(e) !== signatures[i] || !visible(e)) return false;
            if (rect(e).some((v,j) => v !== b[j])) return false;
            return e.contains(document.elementFromPoint((b[0]+b[2])/2,(b[1]+b[3])/2));
        }
        return ({row, col, chord, point}) => {
            if (!root.isConnected || document.hidden) throw Error("网页棋盘已隐藏或替换");
            if (indicators.some((e,i) => !root.contains(e) || e.className !== indicatorStates[i])) return null;
            const idx = row*cols+col;
            if (!unchanged(options.wave) || !unchanged(idx)) return null;
            if (chord) {
                for (let r=Math.max(0,row-1); r<=Math.min(rows-1,row+1); ++r)
                    for (let c=Math.max(0,col-1); c<=Math.min(cols-1,col+1); ++c)
                        if (!unchanged(r*cols+c)) return null;
            }
            const e = ordered[idx].e;
            return !point || e.contains(document.elementFromPoint(...point)) ? e : null;
        };
    }
    return options.json ? JSON.stringify(snapshot) : snapshot;
}
