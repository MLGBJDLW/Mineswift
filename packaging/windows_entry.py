from pathlib import Path
from hashlib import sha256
import json
import sys


def self_test(path):
    import tkinter as tk
    import numpy as np
    from ms import __version__
    from ms.app import App
    from ms.board import Board
    from ms.native import core
    from ms.play_web import (DEFAULT_STRATEGY, DISTILLED_WEIGHTS, STAGE3_WEIGHTS,
                             STRATEGY_LABELS, explain, load_policy)
    from ms.tile_expert import WEIGHTS as glyph_weights, load as load_expert, previous_rgb, fused, contrast
    from ms.polygon_vision import WEIGHTS as polygon_weights, classifier as polygon_net, contrast_reader
    from ms.frontier import SHAPE_WEIGHTS, WEIGHTS as FRONTIER_WEIGHTS
    from ms import extended_endgame
    from ms.wrapping import periodic_policy
    from ms.topology import RULES
    from ms.tile_vision import _printed_models, _question_models, chroma_classifier, load_classifier
    board=Board(1,5,np.array([[-1,-1,1,-1,-1]],np.int8),2)
    policies={}
    default = load_policy(13)
    expected = {"distilled":"belief_counterfactual", "frontier":"frontier_search",
                "frontier-fast":"frontier_fast"}
    if default.name != expected[DEFAULT_STRATEGY]:
        raise RuntimeError(f"unexpected packaged default policy: {default.name}")
    for name in STRATEGY_LABELS:
        policy = default if name == DEFAULT_STRATEGY else load_policy(13, strategy=name)
        move=policy.act(board)
        if not move.cells or not board.covered()[move.cells[0]]:
            raise RuntimeError("packaged policy returned an invalid action")
        policies[name]=move.kind
    midgame = Board(4, 6, np.full((4, 6), -1, np.int8), 6)
    legacy = load_policy(13, strategy="distilled")
    if legacy.act(midgame).kind != "guess" or legacy.reviews != 1:
        raise RuntimeError("packaged legacy policy did not run conditional scoring")
    native = load_policy(13, strategy="frontier")
    corner = np.full((16,30), -1, np.int8)
    corner[7,14] = 3
    test = Board(16,30,corner,99)
    picked = native.act(test)
    if (native.name != "frontier_search" or picked.kind != "guess" or native.fallbacks
            or not native.last_guess.get("estimated_win")):
        raise RuntimeError("packaged frontier search unavailable")
    explain(test,picked.cells[0],"guess",(),native.last_guess)
    if not native.last_guess.get("rollout_worlds") or core.Frontier.maximum_cells()<1024:
        raise RuntimeError("packaged posterior search is incomplete")
    linked_review = False
    if "refinement" in json.loads(FRONTIER_WEIGHTS.read_bytes())["settings"]:
        # A public position from the training diagnostic pool, without the
        # mine layout. The solver has to detect a six-cell exchange itself.
        rows = [
            "F11FF22F11", "11124F3111", "111.3F41223", "1F1.3F5F2F", "12212FF233",
            ".1F113332F", ".111.2F5F4", "11..13FFF", "F1..1F4", "11..113", "22211.2F",
            "FF2F1.2", "23432.2", ".1FF1.2F", ".1221.2", "......1",
        ]
        lookup = {"F": -2, "#": -1, ".": 0, **{str(i): i for i in range(1,9)}}
        cells = np.array([[lookup[x] for x in row.ljust(30, "#")] for row in rows], np.int8)
        review = load_policy(331, strategy="frontier")
        move = review.act(Board(16,30,cells,71))
        if (move.kind != "guess" or move.p_mine != .5 or review.fallbacks or
                review.last_guess.get("exchange_cells") != 6 or
                review.last_guess.get("refinement") != "exchange_review"):
            raise RuntimeError("packaged conditional exchange review failed")
        answer = core.Frontier.end_masks([2,5,2],[1,2,4],1,50000)
        if answer is None or answer[1:3] != (1,2) or not answer[4]:
            raise RuntimeError("packaged endgame search failed")
        linked_review = True
    variants={}
    for kind in RULES[1:]:
        driver=load_policy(13,kind,strategy="frontier")
        visible=np.full((9,14),-1,np.int8)
        visible[4,6]=1
        decision=driver.act(Board(9,14,visible,21))
        if driver.name!="frontier_search" or decision.kind!="guess" or driver.fallbacks:
            raise RuntimeError(f"packaged neighborhood unavailable: {kind}")
        variants[kind]=driver.last_guess["rollout_worlds"]
    wrapped={}
    for kind in RULES:
        agent=periodic_policy(7,kind,(6,8),"frontier-fast")
        cells=np.full((6,8),-1,np.int8)
        cells[0,0]=1
        guess=agent.act(Board(6,8,cells,2))
        if agent.name!="frontier_fast" or guess.kind!="guess" or agent.fallbacks:
            raise RuntimeError("packaged periodic inference is not available")
        wrapped[kind]=len(agent.solver.offsets)
    # One real public position. The ordinary policy reaches its work limit
    # before it can prove the alternative. No hidden layout is present.
    position = (
        "13F4F210001FF3F310112FF3222210","2FFF4F21212234FF112F223FF2FF10",
        "##43F23F4F202F4211F21012344321","##22113F5F202F20011100001FF22F",
        "#4F2013F4210111000001121223F21","##F201F4F101110111112F3F112210",
        "#322122F2112F213F32F33F211F100","##11F232201F22F4F3F34F43221211",
        "##123F2F2121113F3212FF3FF112F1","#211F2223F22123F31012222333F32",
        "##111101F3F2F3F5F31100002FF33F","##332101132313F4F3F100002F33F4",
        "#2FFF32101F21112121111101112FF","####4FF2012F100000001F10000122",
        "######F31011223210001110000000","######3F10001FFF10000000000000",
    )
    cells=np.array([[-1 if v=="#" else -2 if v=="F" else int(v) for v in row] for row in position],np.int8)
    late=Board(16,30,cells,10)
    strong=load_policy(7_224_126,strategy="frontier")
    result=extended_endgame.review(strong,late,strong.act(late))
    if (result.kind!="guess" or result.cells!=((11,0),)
            or strong.last_guess.get("verified_worlds")!=4686
            or strong.last_guess.get("optimal_wins")!=2443):
        raise RuntimeError("packaged extended endgame scoring failed")
    if (load_expert() is None or len(load_expert()[0]) != 2 or previous_rgb() is None
            or fused() is None or contrast() is None or contrast_reader() is None
            or polygon_net().classify[-1].out_features != 17):
        raise RuntimeError("missing stroke or RGB model")
    recognizers=[int(net[0].in_channels) for net in (load_classifier(),chroma_classifier())]
    if core is None or recognizers!=[1,4]:
        raise RuntimeError("missing packaged native or vision backend")
    if _question_models() is None or _printed_models() is None:
        raise RuntimeError("missing question-mark or printed-symbol model")
    worlds = core.fixed_worlds(3, 1, 3)
    path_tree = core.path_search([2, 5, 2], worlds)
    if path_tree is None or not path_tree.compare(0, [0, 1, 2], 1000)[3]:
        raise RuntimeError("packaged path search did not finish")
    table=core.Partitions([1],[[1]],True)
    if table.compare(0,[0],1,20)!=(0,1,1,True):
        raise RuntimeError("packaged native tree returned an incorrect score")
    root=tk.Tk()
    root.withdraw()
    app=App(root)
    root.update_idletasks()
    app.target_box.set("https://example.invalid/")
    desktop_strategy = app.spec()["strategy"]
    app.format.set("8x10/12")
    app.strategy.set(extended_endgame.LABEL)
    for i,kind in enumerate(RULES):
        app.rule.current(len(RULES)+i)
        current=app.spec()
        if (current["rules"]!=kind or not current["wrapped"] or
                current["strategy"]!="frontier" or not current["extended_endgame"]):
            raise RuntimeError("incorrect packaged strategy or neighbor selector")
    app.close()
    app.thread.join(timeout=2)
    root.destroy()
    if desktop_strategy != DEFAULT_STRATEGY:
        raise RuntimeError(f"unexpected desktop default strategy: {desktop_strategy}")
    weights = FRONTIER_WEIGHTS if DEFAULT_STRATEGY.startswith("frontier") else DISTILLED_WEIGHTS
    Path(path).write_text(json.dumps(dict(version=__version__,policies=policies,vision_channels=recognizers,native=True,
                                         zobrist=True,conditional_review=True,desktop_window=True,
                                         question_marks=True,printed_symbols=True,path_search=True,
                                         stage3_weights_sha256=sha256(STAGE3_WEIGHTS.read_bytes()).hexdigest(),
                                         default_strategy=desktop_strategy, default_policy=default.name,
                                         default_weights=weights.name,
                                         default_weights_sha256=sha256(weights.read_bytes()).hexdigest(),
                                         frontier_sha256=sha256(FRONTIER_WEIGHTS.read_bytes()).hexdigest(),
                                         shapes_sha256=sha256(SHAPE_WEIGHTS.read_bytes()).hexdigest(),
                                         neighborhoods=variants,
                                         periodic_neighborhoods=wrapped,
                                         extended_endgame_worlds=extended_endgame.MAX_WORLDS,
                                         endgame_proof=strong.last_guess,
                                         linked_review=linked_review,
                                         glyph_sha256=sha256(glyph_weights.read_bytes()).hexdigest(),
                                         polygon_sha256=sha256(polygon_weights.read_bytes()).hexdigest(),
                                         posterior_draws=native.last_guess["rollout_worlds"],
                                         legacy_conditional_reviews=legacy.reviews)),encoding="utf8")


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--self-test":
        try:
            self_test(sys.argv[2])
        except Exception:
            import traceback
            Path(sys.argv[2]).write_text(json.dumps({"error":traceback.format_exc()}),encoding="utf8")
            raise SystemExit(1)
    else:
        from ms.app import main
        main(sys.argv[1] if len(sys.argv) == 2 else None)
