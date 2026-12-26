"""Balanced training and independent font splits for screenshot recognition."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.train_tile_vision import display_digit, draw_icon, squared_digit
from ms.perception import _FONT5X7
from ms.tile_expert import QUESTION_CLASS, tile_rgb
from ms.tile_surfaces import interior, residual_symbol
from ms.tile_vision import FLAG_CLASS, MINE_CLASS, OTHER, SIZE, observe

TRAIN = (
    "arial",
    "arialbd",
    "ariblk",
    "segoeui",
    "segoeuib",
    "consolab",
    "impact",
    "calibrib",
    "timesbd",
    "bahnschrift",
    "courbd",
    "framd",
    "lucon",
    "seguisb",
    "constanb",
    "simsun.ttc",
    "msyhbd.ttc",
    "Dengb",
    "comicbd",
    "rockb",
    "seguisbi",
    "arialbi",
    "SitkaB.ttc",
    "bookosb",
    "cambria.ttc",
    "times",
    "tahoma",
    "twcenmt",
    "GOTHICB",
    "verdanab",
)
VALID = ("georgiab", "trebucbd", "corbelb", "palab", "verdana", "BOD_B", "gillub", "CENTURY")
TEST = ("Candarab", "Gabriola", "SitkaZ.ttc", "BELLB", "LBRITE", "HARLOWSI", "BRITANIC", "ELEPHNT")
EXTRA = (
    *TEST,
    "ALGER",
    "AGENCYB",
    "ANTQUABI",
    "ARLRDBD",
    "BROADW",
    "BOOKOSBI",
    "BAUHS93",
    "CALISTB",
    "CASTELAR",
    "CENSCBK",
    "CENTAUR",
    "COOPBL",
    "COPRGTB",
    "ERASBD",
    "FELIXTI",
    "FORTE",
    "FRAHVIT",
    "FRADMCN",
    "FZSTK",
    "GILLUBCD",
    "GOTHICBI",
    "GOUDOSB",
    "Inkfree",
    "IMPRISHA",
    "JOKERMAN",
    "LTYPEB",
    "LTYPEBO",
    "MGOTHIC",
    "MOD20",
    "REFSAN",
    "ROCKEB",
    "STENCIL",
    "SIMYOU",
    "STKAITI",
    "SIMHEI",
    "STXIHEI",
    "STZHONGS",
    "GADUGIB",
    "TAHOMABD",
    "comic",
    "segoeprb",
    "segoescb",
    "segoeuiz",
    "seguibl",
    "timesbi",
    "verdanaz",
    "tccm____",
    "courbi",
    "sylfaen",
    "corbelz",
    "consolaz",
    "ebrimabd",
    "arialbd",
    "ariblk",
    "framd",
)
CHECK = (
    "DUBAI-BOLD",
    "GARABD",
    "malgunbd",
    "msyi",
    "OCRAEXT",
    "LSANSD",
    "Lato-Bold",
    "STFANGSO",
    "HARNGTON",
    "LFAXD",
)
# Reserve the Garamond, Malgun, Lucida Sans and Lucida Fax families for the
# independent board matrix. No copies of fonts are distributed.
HARD = (
    "DUBAI-BOLD",
    "msyi",
    "OCRAEXT",
    "Lato-Bold",
    "STFANGSO",
    "HARNGTON",
    "BOD_BLAI",
    "BOD_CR",
    "Dengl",
    "FRAHV",
    "FZSTK",
    "FZYTK",
    "HATTEN",
    "HARLOWSI",
    "INKFREE",
    "LTYPEBO",
    "MAGNETOB",
    "MISTRAL",
    "MTCORSVA",
    "ONYX",
    "PERB____",
    "STENCIL",
    "STKAITI",
    "STSONG",
    "STXINGKA",
    "SIMLI",
    "SCRIPTBL",
    "ShowG",
    "TCMI____",
    "TEMPSITC",
    "VINERITC",
    "VLADIMIR",
    "VIVALDII",
    "courbi",
    "framdcn",
    "seguisym",
    "yumin",
    "seguili",
    "sitkavf",
    "ariblk",
)
SEALED = (
    "JAVATEXT",
    "l_10646",
    "LeelUIsl",
    "MSUIGHUB",
    "monbaiti",
    "GILSANUB",
    "PERTIBD",
    "phagspab",
    "PAPYRUS",
    "ROCCB___",
    "mmrtextb",
    "taileb",
)
READBACK = (
    "BASKVILL",
    "BRLNSB",
    "CURLZ___",
    "GIGI",
    "GLECB",
    "HTOWERT",
    "JUICE___",
    "LeelaUIb",
    "MAIAN",
    "PRISTINA",
    "simfang",
    "simkai",
    "STLITI",
    "STHUPO",
    "STCAIYUN",
    "STXINWEI",
    "TCCEB",
    "taile",
    "ntailub",
    "mvboli",
)
# Additional training faces. Keep all three previous validation families
# and the new independent font files out of these augmented samples.
VARIANTS = (
    "AGENCYR",
    "ANTQUAB",
    "ANTQUAI",
    "ARIALN",
    "ARIALNB",
    "ARIALNBI",
    "ARIALNI",
    "BELLI",
    "BERNHC",
    "BOD_CB",
    "BOD_BLAR",
    "BOD_R",
    "BOD_PSTC",
    "BOOKOS",
    "BOOKOSI",
    "BRADHITC",
    "BRUSHSCI",
    "CALIFB",
    "CALIST",
    "CALISTBI",
    "CHILLER",
    "COLONNA",
    "COPRGTL",
    "Candara",
    "Candarai",
    "Candaral",
    "DUBAI-MEDIUM",
    "Deng",
    "ELEPHNTI",
    "ERASDEMI",
    "ENGR",
    "ERASLGHT",
    "ERASMD",
    "FRABK",
    "FRABKIT",
    "FRADM",
    "FRADMIT",
    "FREESCPT",
    "GILBI___",
    "GILC____",
    "GLSNECB",
    "GOTHIC",
    "GOUDOS",
    "GOUDYSTO",
    "INFROMAN",
    "ITCBLKAD",
    "ITCEDSCR",
    "KUNSTLER",
    "LBRITEI",
    "LBRITEDI",
    "LTYPE",
    "LTYPEO",
    "LCALLIG",
    "Lato-Regular",
    "NIAGSOL",
    "OLDENGL",
    "PALSCRI",
    "PERI____",
    "ROCK",
    "ROCKBI",
    "SCHLBKB",
    "SCHLBKI",
    "SCHLBKBI",
    "SNAP____",
    "SegUIVar",
    "SitkaVF-Italic",
    "YuGothM.ttc",
    "YuGothB.ttc",
    "ariali",
    "calibri",
    "calibril",
    "calibriz",
    "cambriab",
    "cambriai",
    "comicz",
    "consola",
    "consolai",
    "constan",
    "constanz",
    "cour",
    "couri",
    "ebrima",
    "framdit",
    "gadugi",
    "himalaya",
    "micross",
    "meiryob.ttc",
    "msgothic.ttc",
    "msyh.ttc",
    "msjhl.ttc",
    "msyhbd.ttc",
    "segoepr",
    "segoesc",
    "segoeuil",
    "segoeuii",
    "seguibli",
    "seguili",
    "timesi",
    "yuminl",
)
CHALLENGE = (
    "BIZ-UDGothicB.ttc",
    "BIZ-UDMinchoM.ttc",
    "FRSCRIPT",
    "FTLTLT",
    "ITCKRIST",
    "LATINWD",
    "LHANDW",
    "MATURASC",
    "Nirmala.ttc",
    "NotoSansSC-Medium.otf",
    "NotoSerifSC-VF",
    "PARCHM",
    "PLAYBILL",
    "POORICH",
    "RAGE",
    "RAVIE",
    "UDDigiKyokashoN-B.ttc",
    "mingliub.ttc",
    "msmincho.ttc",
    "QiheiLenovo-60S",
)
SLOPE = (
    "BELL",
    "BOD_BI",
    "BOD_CBI",
    "BOD_CI",
    "BOD_I",
    "CALIFI",
    "CALIFR",
    "CALISTI",
    "Candarali",
    "Candaraz",
    "DUBAI-LIGHT",
    "DUBAI-REGULAR",
    "GILB____",
    "GILI____",
    "GIL_____",
    "GOTHICI",
    "GOUDOSI",
    "LBRITED",
    "NIAGENG",
    "ROCKI",
    "TCBI____",
    "TCB_____",
    "TCCB____",
    "TCM_____",
    "YuGothR.ttc",
    "calibrii",
    "calibrili",
    "cambriaz",
    "comici",
    "constani",
    "meiryo.ttc",
    "msyhl.ttc",
    "segoeuisl",
    "seguisli",
    "yumindb",
    "impact",
    "STENCIL",
    "HARLOWSI",
    "MISTRAL",
    "MAGNETOB",
    "STKAITI",
)
UNSEEN = (
    "BKANT",
    "BRLNSDB",
    "BRLNSR",
    "HYZhongHeiTi-197",
    "LEELAWAD",
    "LEELAWDB",
    "MSUIGHUR",
    "NotoSansJP-VF",
    "NotoSerifJP-VF",
    "PERBI___",
    "PERTILI",
    "ROCC____",
    "corbell",
    "corbelli",
    "georgiai",
    "georgiaz",
    "mmrtext",
    "msjh.ttc",
    "msjhbd.ttc",
    "ntailu",
    "palabi",
    "palai",
    "phagspa",
    "trebucbi",
    "trebucit",
    "verdanai",
)
PALETTE = np.array(
    [
        [200, 200, 200],
        [0, 0, 255],
        [0, 128, 0],
        [255, 0, 0],
        [0, 0, 128],
        [128, 0, 0],
        [0, 128, 128],
        [0, 0, 0],
        [128, 128, 128],
        [225, 26, 40],
        [19, 19, 19],
        [60, 103, 44],
        [24, 26, 28],
    ],
    np.float32,
)
MIX = [1, 2, 3, 4, 5, 6, 7, 8] * 3 + [
    6,
    7,
    7,
    8,
    8,
    0,
    9,
    9,
    9,
    10,
    10,
    10,
    11,
    11,
    11,
    11,
    11,
    11,
    12,
    12,
    12,
]


def fonts(split):
    names = {
        "train": TRAIN,
        "valid": VALID,
        "test": TEST,
        "extra": EXTRA,
        "check": CHECK,
        "hard": HARD,
        "sealed": SEALED,
        "rare": (*TRAIN, *EXTRA, *HARD),
        "readback": READBACK,
        "variants": VARIANTS,
        "challenge": CHALLENGE,
        "slope": SLOPE,
        "unseen": UNSEEN,
    }[split]
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return [
        path / name if "." in name else path / (name + ".ttf")
        for name in names
        if (path / name if "." in name else path / (name + ".ttf")).is_file()
    ]


def bank(split):
    data = {i: [] for i in range(1, QUESTION_CLASS + 1)}
    for path in fonts(split):
        for size in (13, 18, 31, 64):
            font = ImageFont.truetype(str(path), size)
            alphabet = "12345678?X+AZ@%*/!#KFHPT"
            if split == "slope":
                alphabet += "TYzZJJSILlF|/+-"
            for char in alphabet:
                q = int(char) if char.isdigit() else QUESTION_CLASS if char == "?" else OTHER
                try:
                    bbox = font.getbbox(char)
                    if bbox[0] == bbox[2] or bbox[1] == bbox[3]:
                        continue
                    im = Image.new("L", (bbox[2] - bbox[0] + 6, bbox[3] - bbox[1] + 6))
                    ImageDraw.Draw(im).text((3 - bbox[0], 3 - bbox[1]), char, font=font, fill=255)
                except OSError as exc:
                    print("Unavailable local glyph", path.name, size, char, exc, flush=True)
                    continue
                if (
                    split in ("variants", "challenge", "slope", "unseen")
                    and im.getextrema()[1] < 128
                ):
                    continue
                data[q].append(np.asarray(im))
    if split in ("train", "rare"):
        for n, rows in _FONT5X7.items():
            data[n].extend([np.uint8(np.array([list(row) for row in rows]) == "#") * 255] * 12)
        for face in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for weight in (1, 3, 5):
                for char in "12345678?":
                    glyph = np.zeros((80, 80), np.uint8)
                    cv2.putText(glyph, char, (8, 61), face, 1.8, 255, weight, cv2.LINE_AA)
                    data[QUESTION_CLASS if char == "?" else int(char)].append(glyph)
    if not all(data[n] for n in (*range(1, 9), OTHER, QUESTION_CLASS)):
        raise RuntimeError(f"no local font for the {split} split")
    return data


def mask(label, glyphs, rng, split):
    mode = rng.random()
    if label in (FLAG_CLASS, MINE_CLASS) or (label == OTHER and mode < 0.48):
        glyph = draw_icon(label, rng, colour_tiles=True, mix_monochrome=True)
    elif label <= 8 and split in ("train", "extra", "rare") and mode < 0.19:
        glyph = display_digit(label, rng) if mode < 0.10 else squared_digit(label, rng)
    else:
        glyph = glyphs[label][rng.integers(len(glyphs[label]))]
    if label == 7 and rng.random() < 0.25:
        glyph = glyph.copy()
        h, w = glyph.shape
        cv2.line(
            glyph,
            (int(w * 0.23), h // 2),
            (int(w * 0.79), h // 2),
            255,
            max(1, h // 16),
            cv2.LINE_AA,
        )
    if split in ("extra", "hard", "rare", "variants", "slope") and rng.random() < 0.28:
        h, w = glyph.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-6, 6), 0.94)
        glyph = cv2.warpAffine(glyph, matrix, (w, h), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.23 and min(glyph.shape) >= 12:
        span = max(2, round(max(glyph.shape) * rng.uniform(0.015, 0.065)))
        glyph = cv2.dilate(glyph, np.ones((span, span), np.uint8))
    x, y, w, h = cv2.boundingRect(np.uint8(glyph > 56))
    if not w or not h:
        # A very thin locally installed face can lose all its ink after
        # antialiasing. Choose a visible example of the same class.
        glyph = next((g for g in glyphs[label] if g.max() > 128), None)
        if glyph is None:
            raise ValueError(f"no legible examples of class {label}")
        x, y, w, h = cv2.boundingRect(np.uint8(glyph > 56))
    return glyph[y : y + h, x : x + w]


def palette(q, rng):
    mode = rng.random()
    if mode < 0.3:
        bg = np.full(3, rng.integers(170, 231), np.float32)
        fg = PALETTE[q] + rng.integers(-18, 19, 3)
    else:
        bg = rng.integers(5, 250, 3).astype(np.float32)
        if mode < 0.5:
            bg[:] = rng.integers(10, 90)
        if mode < 0.65:
            fg = rng.integers(0, 256, 3)
        elif mode < 0.85:
            fg = PALETTE[q] if bg.mean() > 124 else 255 - PALETTE[q]
        else:
            fg = np.full(3, rng.integers(0, 106) if bg.mean() > 124 else rng.integers(145, 256))
    if np.linalg.norm(bg - fg) < 48:
        fg = np.full(3, 240 if bg.mean() < 128 else 25)
    return bg, np.float32(np.clip(fg, 0, 255))


def render(label, glyphs, rng, split):
    pitch = int(
        rng.choice([12, 13, 14, 15, 16, 16, 17, 18, 19, 20, 22, 24, 25, 28, 30, 32, 34, 38, 42, 48])
    )
    bg, fg = palette(label, rng)
    if split in ("rare", "variants", "slope") and rng.random() < 0.28:
        # Dark sevens and faint eights are common on neutral flat keys.
        # Render the same neutral palette for other symbols as hard negatives.
        bg = np.full(3, rng.uniform(155, 239), np.float32)
        fg = np.full(3, rng.uniform(0, min(bg[0] - 38, 146)), np.float32)
    image = np.broadcast_to(bg, (pitch, pitch, 3)).copy()
    if rng.random() < 0.32:
        image += rng.uniform(-9, 9) * np.linspace(-1, 1, pitch, dtype=np.float32)[:, None, None]
    if rng.random() < 0.16:
        image += rng.normal(0, rng.uniform(0.5, 3.0), (pitch, pitch, 1)).astype(np.float32)
    edge = rng.integers(0, 4)
    if edge:
        thickness = max(1, round(pitch * rng.uniform(0.02, 0.095)))
        shade = rng.uniform(-65, 65)
        image[:thickness] += shade
        image[:, :thickness] += shade
        image[-thickness:] += -shade if edge == 1 else shade
        image[:, -thickness:] += -shade if edge == 1 else shade
    plain = image.copy()
    if label:
        glyph = mask(label, glyphs, rng, split)
        slope = rng.uniform(0.39, 0.78) * pitch / max(glyph.shape)
        aspect = rng.uniform(0.83, 1.14)
        w = min(pitch - 2, max(3, round(glyph.shape[1] * slope * aspect)))
        h = min(pitch - 2, max(4, round(glyph.shape[0] * slope)))
        method = int(
            rng.choice(
                [
                    cv2.INTER_AREA,
                    cv2.INTER_AREA,
                    cv2.INTER_LINEAR,
                    cv2.INTER_CUBIC,
                    cv2.INTER_NEAREST,
                ]
            )
        )
        g = cv2.resize(glyph, (w, h), interpolation=method).astype(np.float32)
        if rng.random() < 0.13:
            g = np.float32(g > 95) * 255
        if split in ("rare", "variants", "slope") and rng.random() < 0.28:
            g = cv2.GaussianBlur(g, (3, 3), float(rng.uniform(0.38, 0.8)))
        a = g[..., None] / 255
        dx, dy = rng.integers(-1, 2, 2)
        x = int(np.clip((pitch - w) // 2 + dx, 0, pitch - w))
        y = int(np.clip((pitch - h) // 2 + dy, 0, pitch - h))
        paint = np.broadcast_to(fg, (h, w, 3)).copy()
        if label == FLAG_CLASS and rng.random() < 0.67:
            paint[h // 2 :] = rng.integers(0, 60, 3)
        image[y : y + h, x : x + w] = image[y : y + h, x : x + w] * (1 - a) + paint * a
    if split in ("variants", "slope") and rng.random() < (0.50 if split == "slope" else 0.25):
        # Fractional raster scales and RGB subpixel offsets occur together
        # in screenshots. Resample the unmarked face with the same transform.
        side = max(9, round(pitch * rng.uniform(0.57, 1.5)))
        if rng.random() < 0.4:
            offset = rng.uniform(0.18, 0.48)
            for channel in (0, 2):
                matrix = np.float32([[1, 0, offset * (channel - 1)], [0, 1, 0]])
                for source in (image, plain):
                    source[:, :, channel] = cv2.warpAffine(
                        source[:, :, channel],
                        matrix,
                        (pitch, pitch),
                        borderMode=cv2.BORDER_REPLICATE,
                    )
        methods = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]
        if split == "slope":
            methods.extend([cv2.INTER_NEAREST, cv2.INTER_NEAREST_EXACT])
        interpolation = int(rng.choice(methods))
        image, plain = (
            cv2.resize(src, (side, side), interpolation=interpolation) for src in (image, plain)
        )
        pitch = side
    if rng.random() < 0.35:
        warp = np.float32([[1, 0, rng.uniform(-0.75, 0.75)], [0, 1, rng.uniform(-0.75, 0.75)]])

        def translate(x):
            return cv2.warpAffine(
                x, warp, (pitch, pitch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        image, plain = translate(image), translate(plain)
    return np.uint8(image.clip(0, 255)), np.uint8(plain.clip(0, 255))


def encode(tile, blank=None):
    rgb = tile_rgb(tile)
    if blank is None:
        _, symbol = observe(interior(tile))
    else:
        delta = np.abs(interior(tile).astype(np.int16) - interior(blank))
        symbol = residual_symbol(delta)
    return (np.zeros((SIZE, SIZE), np.uint8) if symbol is None else symbol), rgb


def generate(args):
    cv2.setNumThreads(1)
    out = args.folder / args.split
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "split": args.split,
        "fonts": [p.name for p in fonts(args.split)],
        "seed": args.seed,
        "examples": args.count,
        "part": args.part,
    }
    (out / "fonts.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    glyphs = bank(args.split)
    for first in range(0, args.count, args.part):
        t = perf_counter()
        path = out / f"synth-{first:07}.npz"
        if path.is_file():
            continue
        rng = np.random.default_rng([args.seed, first])
        records = []
        labels = MIX
        if args.split == "rare":
            labels = [1, 2, 3, 4, 5, 6, 8, 8, 0, 9, 9, 10, 11, 11, 12, 12] + [7] * 8
        elif args.split == "variants":
            labels = [1, 2, 3, 4, 5, 6, 7, 8] * 5 + [
                1,
                1,
                2,
                2,
                7,
                7,
                8,
                8,
                0,
                9,
                9,
                10,
                10,
                11,
                11,
                11,
                11,
                12,
                12,
            ]
        elif args.split == "slope":
            labels = (
                [1, 2, 3, 4, 5, 6, 7, 8] * 3
                + [7, 7, 7, 7, 7, 8, 8, 8, 1, 1, 0, 9, 9, 10, 12, 12]
                + [11] * 9
            )
        for label in rng.choice(labels, min(args.part, args.count - first)):
            tile, blank = render(int(label), glyphs, rng, args.split)
            ink, rgb = encode(tile, blank if rng.random() < 0.2 else None)
            records.append((ink, rgb, label))
        symbols, rgbs, labels = zip(*records)
        np.savez(path, ink=np.stack(symbols), rgb=np.stack(rgbs), labels=np.array(labels, np.int64))
        print(args.split, first + len(records), round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "split",
        choices=(
            "train",
            "valid",
            "test",
            "extra",
            "check",
            "hard",
            "sealed",
            "rare",
            "readback",
            "variants",
            "challenge",
            "slope",
            "unseen",
        ),
    )
    p.add_argument("count", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("--part", type=int, default=5000)
    generate(p.parse_args())
