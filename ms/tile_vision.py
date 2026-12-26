"""Colour-independent symbol recognition for captured Minesweeper cells."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "tile_vision.pt"
SIZE = 24
FLAG_CLASS, MINE_CLASS, OTHER = 9, 10, 11
MIN_CONFIDENCE = 0.995


def mine_silhouette(symbol):
    """Exclude isolated solid blocks and thin bevel rims from a predicted mine."""
    _, _, stats, centres = cv2.connectedComponentsWithStats(np.uint8(symbol >= 96))
    midpoint = (np.asarray(symbol.shape[::-1]) - 1) / 2
    return any(
        min(w, h) >= 5 and .22 < area / (w * h) < .88
        and np.max(np.abs(centre - midpoint)) <= 4
        for (_, _, w, h, area), centre in zip(stats[1:], centres[1:])
    )


def raised_pennant(tile):
    """A dark, tiny waving flag on a red, still-raised button.

    A red face alone is insufficient. Inspect the unscaled alpha fringe
    for a pole continuing below one side of the cloth. A flat red explosion
    has no raised rim. The caller also checks repetition and a mine proof.
    """
    h, w = tile.shape[:2]
    if min(h, w) < 12:
        return None
    p = tile.astype(np.float32)
    top = p[0, w//4:3*w//4]
    bottom = p[-1, w//4:3*w//4]
    left = p[h//4:3*h//4, 0]
    right = p[h//4:3*h//4, -1]
    if min((top-bottom).mean(), (left-right).mean()) < 36:
        return None
    dy, dx = max(2, round(h*.14)), max(2, round(w*.14))
    core = p[dy:-dy,dx:-dx]
    bg = np.median(core, axis=(0,1))
    if bg[0] < 165 or bg[0] - max(bg[1:]) < 88 or abs(bg[1]-bg[2]) > 24:
        return None
    alpha = 1-core[:,:,0]/bg[0]
    dark = alpha > .48
    x,y,bw,bh = cv2.boundingRect(np.uint8(dark))
    if not (3 <= bw < .62*w and 2 <= bh < .47*h and .035 <= dark.mean() <= .32
            and .28*w <= x+dx+bw/2 <= .72*w and y+bh < len(alpha)):
        return None
    if dark[y:y+bh,x:x+bw].mean() < .50:
        return None
    # A one-pixel antialiased pole may never reach the cloth's full opacity.
    post = (alpha > .14)[y:y+bh+1]
    if not any((j <= x+1 or j >= x+bw-2) and post[:,j].all()
               for j in range(max(0,x-2), min(post.shape[1],x+bw+2))):
        return None
    if post[-1,max(0,x-2):x+bw+2].sum() > max(2,bw//2):
        return None
    return tuple(bg.astype(int)), dark.shape, dark.tobytes()


class TileNet(nn.Sequential):
    def __init__(self,channels=1,classes=OTHER+1):
        super().__init__(
            nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(48 * 6 * 6, 64), nn.ReLU(),
            nn.Linear(64, classes),
        )


def normalize_symbol(ink):
    """Scale the foreground into a common frame while preserving its aspect ratio."""
    out = np.zeros((SIZE, SIZE), np.uint8)
    points = cv2.findNonZero(np.uint8(ink >= 64))
    if points is None:
        return out
    x, y, w, h = cv2.boundingRect(points)
    scale = (SIZE - 4) / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(ink[y:y+h, x:x+w], (width, height), interpolation=cv2.INTER_AREA)
    x, y = (SIZE - width) // 2, (SIZE - height) // 2
    out[y:y+height, x:x+width] = small
    return out


def observe(interior):
    """Return surface colour and a normalised symbol, or None for a uniform face."""
    # A wide, bold number can occupy most of a small cell. Sample the outline
    # of the inset face before estimating contrast, including on dark backgrounds.
    rim = np.concatenate((interior[0], interior[-1], interior[1:-1, 0], interior[1:-1, -1]))
    background = np.median(rim, axis=0).astype(np.float32)
    distance = np.linalg.norm(interior.astype(np.float32) - background, axis=2)
    pad = max(1, round(min(distance.shape) * .06))
    core = interior[pad:-pad, pad:-pad].astype(np.float32)
    if core.size and np.ptp(core, axis=(0, 1)).max() <= 16:
        # A bevel can tint the outer rim. A shallow linear background gradient
        # can also span the entire face. A localised faint stroke must survive.
        centre = np.median(core, axis=(0, 1))
        if np.max(np.abs(centre - background)) <= 12:
            h, w = core.shape[:2]
            if np.all(core == core[0, 0]):
                return centre, None
            # Fit all rows and columns. At fractional zoom, quantisation at
            # either endpoint alone can move a faint gradient by a full level.
            x = np.arange(w, dtype=np.float32) - (w - 1) / 2
            y = np.arange(h, dtype=np.float32) - (h - 1) / 2
            dx = (x @ core.mean(axis=0)) / max(x @ x, 1e-6)
            dy = (y @ core.mean(axis=1)) / max(y @ y, 1e-6)
            plane = x[None, :, None] * dx + y[:, None, None] * dy
            residual = core - plane
            if np.ptp(residual, axis=(0, 1)).max() <= 2.5:
                return centre, None
    contrast = float(np.percentile(distance, 98))
    if contrast < 12:
        # A faint marking has insufficient evidence to declare the tile blank.
        return background, np.zeros((SIZE, SIZE), np.uint8)
    ink = np.clip((distance / contrast - 0.12) * (255 / 0.88), 0, 255).astype(np.uint8)
    return background, normalize_symbol(ink)


def chroma_symbol(face,reference=None):
    """Align signed RGB residuals to the exact same character crop as the ink."""
    rim=np.concatenate((face[0],face[-1],face[1:-1,0],face[1:-1,-1]))
    bg=np.median(rim,axis=0) if reference is None else reference
    delta=face.astype(np.float32)-bg
    magnitude=np.linalg.norm(delta,axis=2)
    scale=max(12.,float(np.percentile(magnitude,98)))
    ink=np.clip((magnitude/scale-.12)/.88,0,1).astype(np.float32)
    out=np.zeros((4,SIZE,SIZE),np.float32)
    x,y,w,h=cv2.boundingRect(np.uint8(ink>=.25))
    if w and h:
        ratio=(SIZE-4)/max(w,h)
        nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
        channels=np.dstack((ink,np.clip(delta/scale,-1,1)*ink[...,None])).astype(np.float32)
        crop=cv2.resize(channels[y:y+h,x:x+w],(nw,nh),interpolation=cv2.INTER_AREA)
        ox,oy=(SIZE-nw)//2,(SIZE-nh)//2
        out[:,oy:oy+nh,ox:ox+nw]=crop.transpose(2,0,1)
    return out


@lru_cache(maxsize=1)
def chroma_classifier():
    model=TileNet(4)
    model.load_state_dict(torch.load(WEIGHTS.with_name("tile_chroma.pt"),weights_only=True,map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def corroborate_chroma(symbols,features):
    """A new read needs the same leading label in both independently scored inputs."""
    if not symbols:
        return []
    ink=torch.from_numpy(np.stack(symbols)).unsqueeze(1).float()/255
    gray,first=load_classifier()(ink).softmax(1).max(1)
    conf,second=chroma_classifier()(torch.from_numpy(np.stack(features))).softmax(1).max(1)
    return [int(i) if i==j and g>=.90 and p>=.9995 and 1<=i<OTHER else OTHER
            for i,j,g,p in zip(first.tolist(),second.tolist(),gray.tolist(),conf.tolist())]


@lru_cache(maxsize=1)
def load_classifier():
    torch.set_num_threads(1)
    net = TileNet()
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    return net.eval()


@torch.inference_mode()
def classify(symbols):
    if not len(symbols):
        return []
    inputs = torch.from_numpy(np.stack(symbols)).unsqueeze(1).float().div_(255)
    confidence, labels = load_classifier()(inputs).softmax(dim=1).max(dim=1)
    return [label if score >= MIN_CONFIDENCE and 1 <= label < OTHER else OTHER
            for label, score in zip(labels.tolist(), confidence.tolist())]


@lru_cache(maxsize=1)
def _question_models():
    path = WEIGHTS.with_name("tile_question.pt")
    if not path.is_file():
        return None
    weights = torch.load(path, weights_only=True, map_location="cpu")
    models = [TileNet(channels,2) for channels in (1,4)]
    for model,state in zip(models,weights["models"]):
        model.load_state_dict(state)
        model.eval()
    return models


@torch.inference_mode()
def question_mark(ink, colour):
    # A detached dot beneath the hook is a second, font-independent observation.
    _, _, stats, centres = cv2.connectedComponentsWithStats(np.uint8(ink > 96))
    components = sorted(zip(stats[1:],centres[1:]),key=lambda v:v[0][1])
    if len(components) != 2:
        return False
    (top,_),(dot,dc) = components
    if not (top[1]+top[3] < dot[1] and top[4] > 2*dot[4] and top[0] < dc[0] < top[0]+top[2]):
        return False
    models = _question_models()
    if models is None:
        return False
    views = (torch.from_numpy(ink).float()[None,None]/255,torch.from_numpy(colour)[None])
    return all(model(view).softmax(1)[0,1].item() >= .999 for model,view in zip(models,views))


@lru_cache(1)
def _printed_models():
    path = WEIGHTS.with_name("tile_printed.pt")
    if not path.is_file():
        return None
    checkpoint = torch.load(path,weights_only=True,map_location="cpu")
    models = [TileNet(ch,11) for ch in (1,4)]
    for model,state in zip(models,checkpoint["models"]):
        model.load_state_dict(state)
        model.eval()
    return models,set(checkpoint["enabled"]),checkpoint.get("repeated_f_threshold",1.01)


def _printed_f(ink):
    """Cap-height bar, persistent left stem, and a shorter independent middle bar."""
    def witness(threshold):
        y,x=np.where(ink>threshold)
        if not len(x):
            return False
        face=ink[y.min():y.max()+1,x.min():x.max()+1]>threshold
        h,w=face.shape
        if min(h,w)<5 or face[:,:max(1,2*w//3)].mean(0).max()<=.80:
            return False
        right=np.max(np.where(face,np.arange(w)+1,0),axis=1)
        cap=right[:max(1,h//3)].max()
        neck=right[h//3:max(h//3+1,h//2)].min()
        middle=right[h//2:max(h//2+1,4*h//5)].max()
        return cap>=.8*w and neck<.73*cap and neck+.12*w<=middle<.96*cap
    return sum(witness(level) for level in (52,82,110,145))>=2


@torch.inference_mode()
def printed_symbols(tiles):
    """Require two inset views, each independently corroborated by ink and RGB OCR."""
    bundle = _printed_models()
    if not tiles or bundle is None:
        return [None]*len(tiles)
    models,enabled,f_threshold = bundle
    votes = []
    from collections import Counter
    repeats=Counter((tile.shape,tile.tobytes()) for tile in tiles)
    for fraction in (.12,.20):
        inks,colours,red_legend = [],[],[]
        for tile in tiles:
            h,w = tile.shape[:2]
            y,x = max(1,round(h*fraction)),max(1,round(w*fraction))
            core = tile[y:h-y,x:w-x]
            if min(core.shape[:2]) < 5:
                ink,colour = None,np.zeros((4,SIZE,SIZE),np.float32)
            else:
                _,ink = observe(core)
                colour = chroma_symbol(core)
            inks.append(np.zeros((SIZE,SIZE),np.uint8) if ink is None else ink)
            colours.append(colour)
            rgb=core.astype(np.int16)
            red=(rgb[:,:,0]>100)&(rgb[:,:,0]>rgb[:,:,1]+55)&(rgb[:,:,0]>rgb[:,:,2]+55)
            red_legend.append(.025<red.mean()<.40 and repeats[tile.shape,tile.tobytes()]>=2)
        pair=[]
        for model,batch in zip(models,(torch.from_numpy(np.stack(inks))[:,None].float()/255,
                                       torch.from_numpy(np.stack(colours)))):
            score,label = model(batch).softmax(1).max(1)
            pair.append(list(zip(label.tolist(),score.tolist())))
        votes.append([a if a==b and a in enabled and (min(p,q)>=.9995 or
                          a==9 and p>=.75 and q>=.999 and _printed_f(ink) or
                          a==9 and repeated_red and (p>=.80 and q>=.9995 or p>=.90 and q>=f_threshold)) else None
                      for (a,p),(b,q),ink,repeated_red in zip(*pair,inks,red_legend)])
    return [v[0] if all(x==v[0] for x in v) else None for v in zip(*votes)]
