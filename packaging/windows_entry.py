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
    from ms.play_web import DEFAULT_STRATEGY, DISTILLED_WEIGHTS, STRATEGY_LABELS, load_policy
    from ms.tile_vision import chroma_classifier, load_classifier
    board=Board(1,5,np.array([[-1,-1,1,-1,-1]],np.int8),2)
    policies={}
    default = load_policy(13)
    if default.name != "belief_counterfactual":
        raise RuntimeError(f"unexpected packaged default policy: {default.name}")
    for name in STRATEGY_LABELS:
        policy = default if name == DEFAULT_STRATEGY else load_policy(13, strategy=name)
        move=policy.act(board)
        if not move.cells or not board.covered()[move.cells[0]]:
            raise RuntimeError("packaged policy returned an invalid action")
        policies[name]=move.kind
    midgame = Board(4, 6, np.full((4, 6), -1, np.int8), 6)
    if default.act(midgame).kind != "guess" or default.reviews != 1:
        raise RuntimeError("packaged default did not run conditional scoring")
    recognizers=[int(net[0].in_channels) for net in (load_classifier(),chroma_classifier())]
    if core is None or recognizers!=[1,4]:
        raise RuntimeError("missing packaged native or vision backend")
    table=core.Partitions([1],[[1]],True)
    if table.compare(0,[0],1,20)!=(0,1,1,True):
        raise RuntimeError("packaged native tree returned an incorrect score")
    root=tk.Tk()
    root.withdraw()
    app=App(root)
    root.update_idletasks()
    app.target_box.set("https://example.invalid/")
    desktop_strategy = app.spec()["strategy"]
    app.close()
    app.thread.join(timeout=2)
    root.destroy()
    if desktop_strategy != DEFAULT_STRATEGY:
        raise RuntimeError(f"unexpected desktop default strategy: {desktop_strategy}")
    Path(path).write_text(json.dumps(dict(version=__version__,policies=policies,vision_channels=recognizers,native=True,
                                         zobrist=True,conditional_review=True,desktop_window=True,
                                         default_strategy=desktop_strategy, default_policy=default.name,
                                         default_weights=DISTILLED_WEIGHTS.name,
                                         default_weights_sha256=sha256(DISTILLED_WEIGHTS.read_bytes()).hexdigest(),
                                         default_conditional_reviews=default.reviews)),encoding="utf8")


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
