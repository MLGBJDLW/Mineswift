"""Play a visible web or desktop Minesweeper board with a trained policy."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
from datetime import datetime
import hashlib
import json
from pathlib import Path
import secrets
import sys
import time
from threading import Event

import numpy as np

from .board import Board, COVERED, FLAG, QUESTION, UNREADABLE, Stuck, Unreadable
from .chording import chord_candidates, joint_chord, cursor_route, plan_actions
from .rule_prior import automatic_opening, corner_second, generator_move, masked_move, practical_opening
from .session_results import Results, caption
from .solver import NEIGHBOURS, ORTHOGONAL, Solver, _nbrs, raw_constraints
from .frontier import FrontierPolicy, STRATEGIES as FRONTIER_STRATEGIES
from .topology import POLYGONS, RULES, neighbourhood
from .web_chrome import BoardChanged, ChromeGame, ReadbackError, RestartRound, StopRequested, settled
from .web_vision import Sprites, record_failed_grid

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "belief_rl.pt"
DISTILLED_WEIGHTS = ROOT / "models" / "belief_counterfactual.pt"
STAGE3_WEIGHTS = ROOT / "models" / "belief_stage3.pt"
DEFAULT_STRATEGY = "frontier"
STRATEGY_LABELS = {"distilled": "蒸馏模型", "verified": "基线复核", "partition": "精确残局",
                   "stage3":"第三轮蒸馏", "frontier":"深度推演", "frontier-fast":"快速推演"}


def load_policy(seed, rules="classic", *, review=True, strategy=None, partition_worlds=2048):
    if strategy is None:
        # Historical rollout evaluations request the base actor with review=False.
        strategy = DEFAULT_STRATEGY if review else "verified"
    if strategy not in STRATEGY_LABELS:
        raise ValueError(f"unknown strategy: {strategy}")
    if strategy in FRONTIER_STRATEGIES:
        from .frontier import native_ready

        if native_ready():
            return FrontierPolicy(seed, deep=strategy=="frontier",rules=rules)
        strategy = "distilled"
    if rules in POLYGONS:
        from .policy import ExactSolverPolicy
        policy = ExactSolverPolicy(seed)
        policy.solver = Solver(seed=seed,offsets=neighbourhood(rules))
        return policy
    import torch
    from .belief_rl import BeliefActor
    from .belief_search import RolloutActor
    from .verified_search import VerifiedActor

    torch.set_num_threads(1)
    offsets = ORTHOGONAL if rules == "orthogonal" else NEIGHBOURS
    net = BeliefActor()
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu")["model"])
    if strategy in ("distilled","stage3"):
        from .counterfactual import ConditionalActor, DistilledPolicy, FEATURES, third_generation
        path = DISTILLED_WEIGHTS if strategy=="distilled" else STAGE3_WEIGHTS
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if tuple(checkpoint["features"]) != FEATURES:
            raise ValueError("incompatible conditional model")
        residual = ConditionalActor()
        residual.load_state_dict(checkpoint["model"])
        if strategy=="stage3":
            previous=ConditionalActor()
            previous.load_state_dict(torch.load(DISTILLED_WEIGHTS,weights_only=True,map_location="cpu")["model"])
            return third_generation(net.eval(),residual.eval(),previous.eval(),checkpoint,seed,offsets=offsets)
        return DistilledPolicy(net.eval(), residual.eval(), seed, offsets=offsets)
    if strategy == "partition":
        from .partition_policy import PartitionActor
        return PartitionActor(net.eval(),seed,offsets=offsets,partition_worlds=partition_worlds)
    return (VerifiedActor if review else RolloutActor)(net.eval(), seed, offsets=offsets)


def visible_rows(board):
    symbols = {COVERED: "#", FLAG: "F", QUESTION: "?", UNREADABLE: "·", 10: "⑩", 11: "⑪", 12: "⑫"}
    return ["".join(symbols.get(int(v), str(v)) for v in row) for row in board.cells]


def verify_change(before, after, cell, action, targets=(), *, during_update=False, offsets=NEIGHBOURS):
    if after.status != "playing":
        # The score panel can shift the entire grid on the winning click.
        if before.layout != after.layout and before.layout.geometry()[:2] != after.layout.geometry()[:2]:
            raise Stuck("终局的棋盘尺寸发生变化。")
        if after.status == "lost" and action in ("flag", "unflag", "open", "chord", "wave"):
            raise Stuck("确定步后读到失败表情，请检查本局日志。")
        return
    if (before.layout != after.layout or
            before.board.cells.shape != after.board.cells.shape):
        raise Stuck("操作过程中棋盘位置或尺寸发生变化。")
    a, b = before.board, after.board
    changed = a.cells != b.cells
    reveals = a.covered() & (b.cells >= 0)
    if after.deferred:
        prior=dict(before.deferred)
        for pos,signature in after.deferred:
            if pos in prior and prior[pos]!=signature:
                raise Unreadable("待核验数字仍在变化，未确认落子")
            if action in ("open","wave","chord") and a.covered()[pos] and b.cells[pos]==UNREADABLE:
                # The icon may still be ambiguous. Only a pre-existing
                # safety certificate can remove this cell from the mine pool.
                reveals[pos]=True
            elif a.covered()[pos] and b.cells[pos]==UNREADABLE:
                raise Unreadable("新出现的数字仍不清楚，等待确认后再继续")
    # A previously masked numeral can become uniquely determined after a
    # different safe click. This is not evidence of a new click on that cell.
    resolved = (a.cells == UNREADABLE) & (b.cells >= 0)
    for pos in before.proved_marks:
        resolved[pos] = False
    if action in ("flag", "unflag"):
        targets_after, delta = ((FLAG,), -1) if action == "flag" else ((COVERED, QUESTION), 1)
        other_changes = changed & ~reveals & ~resolved
        other_changes[cell] = False
        if action == "flag" and a.cells[cell] == QUESTION and b.cells[cell] == COVERED:
            targets_after,delta = (COVERED,),0
        possible = not other_changes.any() and b.cells[cell] in (a.cells[cell], *targets_after)
        ok = possible and b.cells[cell] in targets_after and b.mines_left == a.mines_left + delta
        if action=="flag" and cell in after.proved_marks:
            ok = (not other_changes.any() and b.cells[cell]==UNREADABLE and a.cells[cell]==COVERED
                  and b.mines_left==a.mines_left)
        pending = possible and b.mines_left in (a.mines_left, a.mines_left + delta)
    else:
        opens = targets if action in ("chord", "wave") else (cell,)
        additional = a.covered() & b.flags()
        monotone = np.all(~changed | reveals | resolved | additional)
        count = int(additional.sum())
        counter_ok = b.mines_left + count == a.mines_left
        visible = (bool(opens) or action == "wave") and all(reveals[p] for p in opens)
        pending = monotone and (counter_ok or during_update)
        ok = monotone and counter_ok and visible
        if ok and count:
            from .symbol_constraints import proved_auto_flags
            ok = (not np.any(a.cells==UNREADABLE) and bool(opens)
                  and proved_auto_flags(b,additional,offsets))
    if not ok:
        if during_update and pending:
            raise Unreadable("正在等待本次落子的目标格和计数器完成更新")
        raise Stuck("点击后的格子或雷数与预期不符。")


def sync_before_input(port, frame, read_after):
    current = read_after(port)
    if (current.status == "playing" and current.layout == frame.layout
            and current.board.cells.shape == frame.board.cells.shape
            and current.board.mines_left == frame.board.mines_left):
        changed = frame.board.cells != current.board.cells
        allowed = frame.board.covered() | (frame.board.cells == UNREADABLE)
        for pos in frame.proved_marks:
            allowed[pos] = False
        if changed.any() and np.all(allowed[changed] & (current.board.cells[changed] >= 0)):
            return current
    if current.status == "won" and current.layout.geometry() == frame.layout.geometry():
        return current
    raise Stuck("落子前局面已改变，无法确认是同一盘的连续展开。")


def click_and_observe(port, frame, cell, button, read_after, validate, emit, *, retry=False,
                      unchanged_timeout=None):
    started = time.perf_counter()
    port.click(frame, cell, button)
    sent = time.perf_counter()
    row, col = cell[0] + 1, cell[1] + 1
    emit("input_sent", row=row, col=col, button=button, attempt=2 if retry else 1,
         dispatch_ms=round((sent - started)*1000, 1))
    try:
        options = {} if unchanged_timeout is None else {"unchanged_timeout": unchanged_timeout}
        return read_after(port, before=frame, allow_unchanged=True, validate=validate, **options)
    except ReadbackError as exc:
        changed = port.target_changed(cell) if hasattr(port, "target_changed") else None
        emit("input_unconfirmed", row=row, col=col, button=button, target_pixels_changed=changed,
             feedback_ms=round((time.perf_counter()-sent)*1000, 1))
        key = {"left": "左键", "right": "右键", "chord": "双键"}[button]
        detail = {True: "目标格画面已变", False: "目标格画面未变", None: "尚未确认画面变化"}[changed]
        raise ReadbackError(f"第 {row} 行第 {col} 列{key}已发出，{detail}。{exc}") from exc


def execute_wave(port, frame, actions, witness, read_after, emit, *, offsets=NEIGHBOURS):
    sent = []
    open_times = []
    expected = set()
    targets = {p for action in actions for p in action.opens}
    with port.open_wave(frame, witness, targets) as dispatch:
        for action in actions:
            started = time.perf_counter()
            if dispatch(action):
                elapsed = time.perf_counter() - started
                sent.append(action)
                expected.update(action.opens)
                if action.kind == "open":
                    open_times.append(elapsed)
                emit("input_sent", row=action.cell[0]+1, col=action.cell[1]+1,
                     button="chord" if action.kind == "chord" else "left", attempt=1,
                     dispatch_ms=round(elapsed*1000, 1))

    def validate(candidate):
        verify_change(frame, candidate, None, "wave", expected, during_update=True, offsets=offsets)

    after = (read_after(port, before=frame, allow_unchanged=True, validate=validate)
             if sent else read_after(port))
    if not after.matches(frame):
        verify_change(frame, after, None, "wave", expected, offsets=offsets)
    return after, sent, sum(open_times)/len(open_times) if open_times else None


def best_chord(board, physical, safe):
    safe = set(safe)
    if len(safe) < 2:
        return None
    # The logical board treats unverified human flags as covered. Requiring every
    # target to be physically covered excludes anchors that touch such a flag.
    return max(((anchor, opens) for anchor, opens in chord_candidates(board)
                if board.cells[anchor] > 0 and len(opens) >= 2
                and all(p in safe and physical.cells[p] in (COVERED,QUESTION) for p in opens)),
               key=lambda item: len(item[1]), default=None)


def economical_chord(board, physical, safe, flag_cost=1.0, chord_cost=1.0, *, cursor=None):
    return joint_chord(board,physical,safe,flag_cost,chord_cost,cursor)


def explain(board, cell, action, targets, details):
    if action == "opening":
        return details.get("opening_reason","按所选首点规则开局。")
    if action == "guess":
        if "second_move_reason" in details:
            return details["second_move_reason"]
        if details.get("minimum_risk_fallback"):
            return f"推演达到限制，用全盘计数选取低风险格，踩雷率为 {details['mine_risk']:.1%}。"
        if details.get("extra_search")=="optimal" and "extra_gain" in details:
            return (f"完整残局，换格后最优续局可赢的布局从 {details['prior_wins']} 种"
                    f"增至 {details['optimal_wins']} 种，共 {details['verified_worlds']} 种。")
        if details.get("verified_worlds") and "optimal_wins" in details:
            return (f"没有确定步。复核了 {details['verified_worlds']} 种相容雷图，"
                    f"选这格后，后续走最优步可以赢其中 {details['optimal_wins']} 盘。")
        if details.get("refinement")=="endgame_pair":
            return (f"在 {details['compared_worlds']} 种相容布局里，分别算尽两个选点的最优续局。"
                    f"可赢布局从 {details['prior_wins']} 种增至 {details['reviewed_wins']} 种。")
        if details.get("exchange_cells"):
            n=details["exchange_cells"]
            draws=details.get("rollout_worlds",0)
            orient=f"已按 {draws} 组相同的外围布局比较两个方向。" if draws else ""
            return f"这 {n} 格的两种排雷方式在外围无法区分，必须猜一次，踩雷率为 50%。{orient}"
        if details.get("pocket_worlds") and "pocket_wins" in details:
            return (f"封闭区域不再受外部数字影响。局部最优走法可解 "
                    f"{details['pocket_wins']}/{details['pocket_worlds']} 种布局。")
        worlds = details.get("rollout_worlds", 0)
        if details.get("estimated_win") is not None:
            review = f"抽取 {worlds} 个相容布局复核候选格，" if worlds else ""
            minimum=details.get("min_risk")
            tradeoff=(f"最低雷率为 {minimum:.1%}，这里按整局赢面选格。"
                      if minimum is not None and details.get("mine_risk",0)>minimum+.001 else "")
            return f"没有确定步。{tradeoff}{review}模型估计选择这格的整盘胜率为 {details['estimated_win']:.1%}。"
        if worlds and details.get("rollout_wins") is not None:
            return f"没有确定步。选这格后，模型在 {worlds} 种相容雷局中试走赢了 {details['rollout_wins']} 局。"
        return "没有确定步，训练模型根据整盘数字和各格雷率选择了这格。"
    if action == "unflag":
        return "旧旗未经证实，先取下，再读盘决策。"
    if action == "chord":
        return f"数字 {board.cells[cell]} 周围的雷已全部证实并插旗，其余 {len(targets)} 格安全。"
    for p in _nbrs(board.rows, board.cols, *cell):
        clue = int(board.cells[p])
        if clue < 0:
            continue
        adj = [board.cells[q] for q in _nbrs(board.rows, board.cols, *p)]
        flags, covered = adj.count(FLAG), adj.count(COVERED)
        prefix = f"第 {p[0]+1} 行第 {p[1]+1} 列是 {clue}，"
        if action == "open" and flags == clue:
            return prefix + f"周围已有 {flags} 面确定旗，其余格安全。"
        if action == "flag" and clue - flags == covered:
            return prefix + f"还缺 {covered} 颗雷，正好剩 {covered} 格。"
    return "结合整盘数字与剩余雷数，所有相容布局中这格" + ("都是雷。" if action == "flag" else "都安全。")


def play(port, policy, frame, seed, emit, *, chords=True, blind=False, hybrid=False,
         adapt_to_latency=False, read_after=settled, rules="classic", opening="zero", no_guess=False,
         observed_single=None, extended_endgame=False):
    rng = np.random.default_rng(seed)
    counts = Counter()
    durations = {}
    certified_safe = set()
    wrapped=bool(getattr(port,"wrapped",False))
    if wrapped:
        # Ordinary chords use clipped neighborhoods. Only dispatch single
        # inputs on a torus, keeping the actual screen coordinates intact.
        chords=hybrid=adapt_to_latency=False
    slowest_confirmed_input = 0.0
    if getattr(port,"name",None)=="indexed-dom":
        chords=hybrid=False
        if type(getattr(policy, "solver", None)) is Solver:
            from .web_topology import ViewportSolver

            policy.solver = ViewportSolver(policy.solver)
    adapt_to_latency = adapt_to_latency and rules == "classic" and not blind
    open_samples = 0
    if not getattr(port,"supports_chord",True):
        chords = hybrid = False
    waves = (not wrapped and hasattr(port, "open_wave") and not getattr(port,"generic_canvas",False)
             and rules not in POLYGONS)
    flag_cost = chord_cost = 1.0
    if frame.status == "playing":
        trusted = np.zeros(frame.board.cells.shape, dtype=bool)
        limit = frame.board.cells.size * 4 + 2
    else:
        limit = 0
    planning_started = time.perf_counter()
    first, cursor = None, None
    second_table = opening == "single-table"
    if second_table:
        opening = "single"
    automatic_reason=None
    if observed_single is None:
        observed_single=set()
    if opening=="auto":
        opening,automatic_reason=automatic_opening(port,frame.board,rules,observed_single)
    offsets = neighbourhood(rules)
    if wrapped and frame.board is not None:
        from .wrapping import board_offsets
        offsets=board_offsets(rules,frame.board.rows,frame.board.cols,True)
        if getattr(getattr(policy,"solver",None),"offsets",None)!=offsets:
            raise Stuck("环绕规则和求解器不一致，已取消输入。")
        second_table=False
        if opening!="random":
            opening="random"
            automatic_reason="环绕盘没有特殊角格，首点在可操作格中均匀选择。"
    for _ in range(limit):
        if frame.status != "playing":
            break
        physical = frame.board
        targets = ()
        wave = None
        details = {}
        cells = physical.cells.copy()
        # A flag inherited from the human is an annotation until this solver proves it.
        unproved = physical.flags() & ~trusted
        masked = physical.cells == UNREADABLE
        partial = bool(masked.any())
        remembered = trusted & (physical.covered() | masked)
        if np.any(trusted & (physical.cells >= 0)):
            raise Stuck("读盘发现已证实的雷被翻开。")
        cells[unproved] = COVERED
        cells[remembered] = FLAG
        if frame.proved_marks:
            # Resolved logical mines still lack physical flag evidence for a chord.
            partial = bool(np.any(masked & ~trusted))
            chords=hybrid=False
        board = Board(physical.rows, physical.cols, cells,
                      physical.mines_left + int(unproved.sum()) - int(remembered.sum()))
        if not partial and not 0 <= board.mines_left <= int(board.covered().sum()):
            raise Stuck("屏幕计数器与记忆中的雷数不一致。")
        if not partial:
            raw_constraints(board, strict=True, offsets=offsets)
        if not partial and np.all(cells == COVERED) and physical.covered().any():
            cell = practical_opening(physical,opening,rng,rules=rules)
            first = cell[0]*board.cols+cell[1]
            source, action = "opening", "opening"
            reason = automatic_reason or {"zero":"首步保证开空，按盘型选择近角位置。",
                      "single":"首步仅保证本格安全，选择角格。","random":"从可点格中均匀随机选择首点。"}[opening]
            details["opening_reason"] = reason
            details["opening_rule"] = "single-table" if second_table else opening
        else:
            table_move = None
            if partial:
                total = getattr(getattr(port,"reader",None),"total",None)
                known = tuple(p for p,_ in frame.deferred if p in certified_safe and cells[p]==UNREADABLE)
                # An unreadable icon might be a physical flag. A number
                # revealed by a guaranteed left click cannot be one.
                unknown_marks = int(masked.sum()) - len(known)
                budgets = (range(board.mines_left,board.mines_left+unknown_marks+1) if total is None
                           else [total-int((cells==FLAG).sum())])
                move = masked_move(board,offsets=offsets,budgets=budgets,
                                   targets=physical.cells==COVERED,proved_open=known)
                if move is None:
                    if frame.deferred:
                        (r,c),_=frame.deferred[0]
                        raise Unreadable(f"第 {r+1} 行第 {c+1} 列的数字仍有歧义，暂时没有独立确定步。请在原图核对。")
                    raise Unreadable("遮挡外已无对所有相容布局都成立的确定步，请移开遮挡后继续。")
                if frame.deferred:
                    details["deferred_digits"]=[[r+1,c+1] for (r,c),_ in frame.deferred]
            elif no_guess:
                move = Solver(max_nodes=None,offsets=offsets).deduce(board)
                if move is None:
                    move = generator_move(board,first,offsets)
                if move is None:
                    raise Unreadable("无猜规则下尚未证明下一步安全，已暂停。")
            else:
                move = policy.act(board)
                if extended_endgame and move.kind=="guess":
                    from .extended_endgame import review
                    move=review(policy,board,move)
                if second_table and rules == "classic" and move.kind == "guess":
                    table_move = corner_second(physical, first)
                    if table_move is not None:
                        move = table_move
            if move.kind not in ("flag", "open", "guess") or not move.cells:
                raise Stuck("求解器已无落子，但网页仍显示进行中。")
            if move.kind == "open":
                certified_safe.update(move.cells)
            cell = (cursor_route(move.cells,cursor,first_only=True)[0] if move.kind=="open" and cursor is not None
                    else move.cells[0])
            if not board.covered()[cell]:
                raise Stuck("策略选择了不可操作的格子。")
            source = "model" if move.kind == "guess" else "solver"
            if table_move is not None:
                source = "opening"
            action = move.kind
            reason = move.reason
            if action == "flag" and (blind or hybrid):
                for p in move.cells:
                    trusted[p] = True
                emit("remembered", cells=[(r+1,c+1) for r,c in move.cells])
                continue
            if action == "guess":
                details = ({"second_move_reason": move.reason, "mine_risk": move.p_mine}
                           if table_move is not None else getattr(policy, "last_guess", {}))
            if action == "flag" and unproved[cell]:
                trusted[cell] = True
                emit("confirmed_flag", row=cell[0]+1, col=cell[1]+1)
                continue
            if unproved[cell]:
                action = "unflag"
            if not partial and rules == "classic" and chords and not blind and move.kind == "open":
                if hybrid:
                    price = flag_cost
                    if waves and len(move.cells) > 1 and durations.get("wave_open") and "flag" in durations:
                        # Flags require their own confirmed readback. Additional
                        # safe clicks in this wave share a single settle.
                        price = durations["flag"] / durations["wave_open"]
                    planned = economical_chord(board, physical, move.cells, price, chord_cost, cursor=cursor)
                    if planned:
                        action, cell, targets = planned
                else:
                    planned = best_chord(board, physical, move.cells)
                    if planned:
                        cell, targets = planned
                        action = "chord"
            if waves and not partial and move.kind == "open" and action in ("open", "chord") and len(move.cells) > 1:
                safe = [p for p in move.cells if physical.cells[p] in (COVERED,QUESTION)]
                clues = np.flatnonzero(physical.cells >= 0)
                # Probe the site's first chord in isolation. Each prerequisite flag
                # has already gone through the normal counter and readback checks.
                if len(safe) > 1 and clues.size and (action != "chord" or counts["chords"]):
                    use_chords = action == "chord" and bool(counts["chords"])
                    actions = plan_actions(board, safe, cursor=cursor, physical=physical, chords=use_chords)
                    if len(actions) > 1:
                        wave = actions
                        witness = divmod(int(clues[0]), board.cols)
                        cell, action = actions[0].cell, actions[0].kind
                        targets = tuple(safe)
                        details["wave_gestures"] = len(actions)
        emit("decision", source=source, action=action, row=cell[0]+1, col=cell[1]+1,
             planning_ms=round((time.perf_counter()-planning_started)*1000, 1),
             reason=reason, mines_left=physical.mines_left, board=visible_rows(physical),
             targets=[(r+1,c+1) for r,c in targets], clicks=dict(counts),
             memory=[(int(r)+1,int(c)+1) for r,c in zip(*np.nonzero(remembered))],
             explanation=("有数字待确认，本步在所有可能读数下都成立。" if frame.deferred else
                          f"同一轮已证明 {len(targets)} 格安全，批次结束后核验展开结果。" if wave else
                          explain(board, cell, action, targets, details) if (rules=="classic" and not wrapped) or
                          (action=="guess" and details) else
                           {"guess":"按所选邻域规则评估猜步。","opening":reason,
                           "unflag":"移除未经证实的旗。","flag":"邻域约束证明此格是雷。",
                           "open":"邻域约束证明此格安全。"}[action]), **details)
        button = {"chord": "chord", "flag": "right", "unflag": "right"}.get(action, "left")
        started = time.perf_counter()
        def validate_after(candidate):
            verify_change(frame, candidate, cell, action, targets, during_update=True, offsets=offsets)

        try:
            if wave:
                after, sent, open_time = execute_wave(port, frame, wave, witness, read_after, emit, offsets=offsets)
                if after.matches(frame):
                    # Only a clean, unchanged readback permits returning to the
                    # guarded single-input path. Never replay an uncertain batch.
                    waves = False
                else:
                    if adapt_to_latency and open_time:
                        durations["wave_open"] = .7 * durations.get("wave_open", open_time) + .3 * open_time
                    counts["solver"] += len(sent)
                    for gesture in sent:
                        if gesture.kind == "chord":
                            counts["chords"] += 1
                            counts["chord_targets"] += len(gesture.opens)
                if sent:
                    cursor = sent[-1].cell
                frame = after
                emit("observed", status=frame.status, clicks=dict(counts),
                     wave_sent=len(sent), wave_skipped=len(wave)-len(sent),
                     input_to_read_ms=round((time.perf_counter()-started)*1000, 1),
                     board=visible_rows(frame.board) if frame.board is not None else None)
                planning_started = time.perf_counter()
                continue
            probe = None
            if action == "chord" and not counts["chords"] and slowest_confirmed_input:
                probe = max(.4, min(3., 4 * slowest_confirmed_input))
            if action=="flag" and hasattr(port,"expect_proved_flag"):
                port.expect_proved_flag(frame,cell)
            after = click_and_observe(port, frame, cell, button, read_after, validate_after, emit,
                                      unchanged_timeout=probe)
        except BoardChanged:
            frame = sync_before_input(port, frame, read_after)
            emit("resynced", status=frame.status)
            planning_started = time.perf_counter()
            continue
        unchanged = after.matches(frame)
        if action == "chord" and unchanged:
            chords = False
            emit("chord_unavailable", row=cell[0]+1, col=cell[1]+1,
                 input_to_read_ms=round((time.perf_counter()-started)*1000, 1))
            planning_started = time.perf_counter()
            continue
        if unchanged:
            if action == "flag":
                # A clean timeout on a proved mine: leave it covered physically.
                # Suppress chords so no gesture can rely on a missing physical flag.
                trusted[cell] = True
                blind, chords = True, False
                emit("flag_unavailable", row=cell[0]+1, col=cell[1]+1)
                planning_started = time.perf_counter()
                continue
            if button != "left":
                raise Stuck("右键发出后整盘持续无变化，请检查游戏的标旗设置。")
            # Only repeat a left click after a clean unchanged window. Each port
            # rechecks the target window and full board immediately before input.
            emit("input_retry", row=cell[0]+1, col=cell[1]+1)
            try:
                duration = port.longer_left_press() if hasattr(port, "longer_left_press") else nullcontext()
                with duration:
                    after = click_and_observe(port, frame, cell, button, read_after, validate_after, emit, retry=True)
                    if after.matches(frame):
                        raise Stuck(f"第 {cell[0]+1} 行第 {cell[1]+1} 列再次左击后整盘仍无变化。")
                    verify_change(frame, after, cell, action, targets, offsets=offsets)
            except BoardChanged:
                frame = sync_before_input(port, frame, read_after)
                emit("resynced", status=frame.status)
                planning_started = time.perf_counter()
                continue
        verify_change(frame, after, cell, action, targets, offsets=offsets)
        if (action=="opening" and automatic_reason is not None and not wrapped
                and (after.status=="lost" or (after.board is not None and after.board.cells[cell]>0))):
            observed_single.add((physical.rows,physical.cols,physical.mines_left))
        elapsed = time.perf_counter() - started
        slowest_confirmed_input = max(slowest_confirmed_input, elapsed)
        if adapt_to_latency and chords and not unchanged and action in ("flag", "open", "chord"):
            durations[action] = .7 * durations.get(action, elapsed) + .3 * elapsed
            open_samples += int(action == "open")
            if open_samples >= 2 and "flag" in durations:
                reveal = durations["open"]
                # Only change planning on boards with expensive reveals and
                # substantially cheaper flags. Once virtual flags exist, keep
                # using the planner that checks all required physical flags.
                if reveal >= .15 and durations["flag"] < reveal / 2:
                    hybrid = True
                    flag_cost = durations["flag"] / reveal
                    chord_cost = max(1., durations.get("chord", reveal) / reveal)
                else:
                    flag_cost = chord_cost = 1.0
        counts["unflag" if action == "unflag" else source] += 1
        if action == "chord":
            counts["chords"] += 1
            counts["chord_targets"] += len(targets)
        if action == "flag" and (after.board is None or after.board.cells[cell]==FLAG or cell in after.proved_marks):
            trusted[cell] = True
        cursor, frame = cell, after
        emit("observed", status=frame.status, clicks=dict(counts),
             input_to_read_ms=round(elapsed*1000, 1),
             board=visible_rows(frame.board) if frame.board is not None else None)
        planning_started = time.perf_counter()
    if frame.status == "playing":
        raise Stuck("已达到本盘最大操作数。")
    emit("finished", status=frame.status, clicks=dict(counts))
    return frame.status, counts


class Controls:
    def __init__(self):
        self.stop, self.again, self.auto = Event(), Event(), Event()
        self.blind = Event()
        self.panel_hwnd = 0


def run_rounds(port, frame, seed, emit, *, controls=None, games=None, chords=True, blind=False, hybrid=False, rules="classic",
               opening="zero", no_guess=False, strategy=DEFAULT_STRATEGY, partition_worlds=2048,
               extended_endgame=False):
    emit = Results(emit)
    completed = 0
    number = 0
    observed_single=set()
    while True:
        number += 1
        round_seed = seed + number - 1
        rows = visible_rows(frame.board) if frame.board is not None else []
        bounds = port.screen_bounds(frame.layout) if hasattr(port,"screen_bounds") else frame.layout.bounds()
        emit("layout", bounds=bounds)
        round_blind = controls.blind.is_set() if controls else blind
        emit("attached", round=number, seed=round_seed, status=frame.status, board=rows, blind=round_blind,
             mines_left=frame.board.mines_left if rows else None, opening=opening,no_guess=no_guess)
        try:
            if frame.status == "playing":
                wrapped=bool(getattr(port,"wrapped",False))
                if wrapped:
                    from .wrapping import periodic_policy
                    policy=periodic_policy(round_seed,rules,frame.board.cells.shape,strategy)
                else:
                    policy = load_policy(round_seed, rules, strategy=strategy, partition_worlds=partition_worlds)
                weights = {"distilled": DISTILLED_WEIGHTS, "stage3": STAGE3_WEIGHTS}.get(strategy, WEIGHTS)
                if strategy in FRONTIER_STRATEGIES:
                    weights = policy.checkpoint(frame.board) if isinstance(policy,FrontierPolicy) else DISTILLED_WEIGHTS
                learned = (not wrapped and rules not in POLYGONS) or isinstance(policy,FrontierPolicy)
                emit("policy_loaded", strategy=strategy, policy=policy.name,
                     wrapped=wrapped,extended_endgame=extended_endgame and isinstance(policy,FrontierPolicy),
                     native_unavailable=strategy in FRONTIER_STRATEGIES and not isinstance(policy,FrontierPolicy),
                     weights=weights.name if learned else None,
                     sha256=hashlib.sha256(weights.read_bytes()).hexdigest() if learned else None)
                use_hybrid = hybrid and rules == "classic" and not round_blind and chords
                # Keep inspection, calibration and manual corrections strict.
                # A running round can continue solely with masked proofs.
                readers=[reader for reader in (port,getattr(port,"reader",None),getattr(port,"pixel_reader",None))
                         if hasattr(reader,"defer_digits")]
                previous=[reader.defer_digits for reader in readers]
                try:
                    for reader in readers:
                        reader.defer_digits=True
                    status, counts = play(port, policy, frame, round_seed, emit, chords=chords, blind=round_blind,
                                          hybrid=use_hybrid, adapt_to_latency=hybrid and rules=="classic", rules=rules,
                                          opening=opening,no_guess=no_guess,observed_single=observed_single,
                                          extended_endgame=extended_endgame)
                finally:
                    for reader,value in zip(readers,previous):
                        reader.defer_digits=value
                completed += 1
                if games is not None and completed >= games:
                    return
            else:
                status, counts = frame.status, {}
            if controls is None:
                return
            emit("waiting", status=status, clicks=dict(counts))
            start = time.monotonic()
            while True:
                port.guard()
                if (controls.auto.is_set() or games is not None) and time.monotonic() - start >= 1.25:
                    break
                time.sleep(.05)
        except RestartRound:
            emit("restart_requested", round=number)
        frame = port.restart()
        emit("restarted", next_seed=round_seed+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", help="用独立 Chrome 打开此网址，自动识别棋盘")
    source.add_argument("--cdp", help="连接本机已开启调试的 Chrome，识别可见标签")
    source.add_argument("--desktop", action="store_true", help="用 F8 框选桌面程序或普通浏览器里的棋盘")
    source.add_argument("--window", help="在指定完整标题的桌面窗口中自动找盘，配合 --shape 行 列")
    parser.add_argument("--region", type=int, nargs=4, metavar=("X","Y","W","H"), help="桌面棋盘的物理像素范围")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("ROWS","COLS"), help="桌面棋盘行数和列数")
    parser.add_argument("--covered", type=int, nargs=2, metavar=("ROW","COL"), help="框内的已知未开格，行列从 1 开始")
    parser.add_argument("--tiles", type=Path, help="桌面皮肤 PNG 图块目录")
    parser.add_argument("--classic-colors", action="store_true", help="辅助识别经典灰盘上的红旗和触雷图标")
    parser.add_argument("--sample-tile", action="append", nargs=3, metavar=("LABEL","ROW","COL"),
                        help="从框内指定格保存本皮肤图块，可重复使用；需要 --inspect --tiles")
    parser.add_argument("--mines", type=int, help="桌面或无计数器的语义网格的总雷数")
    parser.add_argument("--rules", choices=RULES, default="classic",
                        help="经典、四邻域、六边形或共顶点三角形")
    parser.add_argument("--scroll-grid",action="store_true",help="拼接具有公开行列编号的可滚动网页棋盘")
    parser.add_argument("--opening", choices=("auto","zero","single","random","single-table"), default="auto",
                        help="single-table 按仅首格安全规则开角，专家盘角格 1 或 2 可采用换角定式")
    parser.add_argument("--no-guess",action="store_true",help="游戏保证从首点起可纯逻辑解完")
    parser.add_argument("--partial",action="store_true",help="遮挡时仅执行可证明的可见确定步")
    parser.add_argument("--strategy", choices=tuple(STRATEGY_LABELS), default=DEFAULT_STRATEGY,
                        help="猜格策略，默认 %(default)s")
    parser.add_argument("--extended-endgame",action="store_true",
                        help="深度推演后追加至多 65,536 种相容布局的残局搜索，复杂局面耗时更长")
    parser.add_argument("--partition-worlds",type=int,choices=range(2,50001),metavar="2..50000",default=2048)
    parser.add_argument("--counter-selector",help="页面上独立显示剩余雷数的可见元素 CSS 选择器")
    parser.add_argument("--counter-region",type=int,nargs=4,help="桌面独立数字计数器的左、上、右、下屏幕像素")
    parser.add_argument("--chroma",action="store_true",help="启用色度辅助图块模型")
    parser.add_argument("--wrap",action="store_true",help="上下、左右边界分别相连的环绕棋盘")
    parser.add_argument("--restart-point", type=int, nargs=2, metavar=("X","Y"), help="桌面游戏重开按钮的物理坐标")
    parser.add_argument("--inspect", action="store_true", help="识别当前局面并退出")
    parser.add_argument("--wait", type=float, default=15, metavar="SECONDS", help="等待已打开的扫雷标签")
    parser.add_argument("--seed", type=int, default=None, help="随机首点种子")
    parser.add_argument("--watch", action="store_true", help="打开实时决策窗，终局后等待 R 或自动续局")
    parser.add_argument("--games", type=int, metavar="N", help="连续完成 N 局后退出")
    parser.add_argument("--no-chord", action="store_true", help="仅使用逐格点击")
    parser.add_argument("--blind", action="store_true", help="盲扫：把确定的雷记在内存中，省去插旗")
    parser.add_argument("--hybrid",action="store_true",help="联合规划插旗与双键，按节省的操作数落子")
    args = parser.parse_args()
    desktop = args.desktop or args.window is not None or args.region is not None
    if args.window and not args.shape:
        parser.error("--window 自动找盘需要 --shape 行 列")
    if args.region and (args.url or args.cdp or args.window):
        parser.error("--region 只能用于桌面捕获")
    if (args.tiles or args.shape or args.covered or args.restart_point or args.classic_colors) and not desktop:
        parser.error("桌面参数需要 --desktop 或 --region")
    if args.sample_tile and not (desktop and args.inspect and args.tiles):
        parser.error("--sample-tile 需要桌面模式、--inspect 和 --tiles 目录")
    if args.mines is not None and args.mines < 1:
        parser.error("--mines 需要正整数")
    if desktop and args.mines is None:
        parser.error("桌面模式需要 --mines 指定游戏的总雷数")
    if args.rules!="classic" and not (desktop or args.url or args.cdp):
        parser.error("变种规则需要显式选择捕获入口")
    if args.wrap and args.strategy not in FRONTIER_STRATEGIES:
        parser.error("环绕盘请选择 frontier 或 frontier-fast，多盘型网络支持跨边界邻接。")
    if args.extended_endgame and args.strategy!="frontier":
        parser.error("--extended-endgame 仅适用于 frontier 深度推演")
    polygon = args.rules in POLYGONS
    if polygon and desktop and not args.shape:
        parser.error("异形截图需 --shape 指定行列数")
    indexed = args.scroll_grid or (polygon and not desktop)
    if indexed and (not (args.url or args.cdp) or args.mines is None):
        parser.error("异形或滚动棋盘需要 --url 或 --cdp，并指定 --mines")
    if args.games is not None and args.games < 1:
        parser.error("--games 需要正整数")
    if args.inspect and (args.games or args.watch):
        parser.error("--inspect 单独使用")
    controls = Controls() if args.watch or args.games else None
    if controls and args.blind:
        controls.blind.set()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    directory = ROOT / "reports" / "web"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl")
    print(f"正在寻找扫雷棋盘。Esc 停止。\n本次记录：{path}", flush=True)
    def work(display):
        port = None
        with path.open("x", encoding="utf-8") as log:
            def emit(event, **values):
                print(json.dumps(dict(event=event, **values), ensure_ascii=False), file=log, flush=True)
                display(event, values)
                if event == "decision":
                    print(f"{values['action']}  第 {values['row']} 行，第 {values['col']} 列", flush=True)
                if event=="policy_loaded" and values.get("native_unavailable"):
                    print("原生推演内核不可用，已切换策略",values["policy"],flush=True)
                if event == "finished":
                    print(f"{'胜利' if values['status']=='won' else '踩雷'}  {values['clicks']}  "
                          f"{caption(values.get('session',{}))}", flush=True)
            try:
                with ExitStack() as stack:
                    if not args.inspect and sys.platform=="win32":
                        stack.enter_context(ChromeGame.one_player())
                    if args.url or args.cdp:
                        from .web_browser import browser_session
                        port = stack.enter_context(browser_session(args.url,args.cdp,max(0,args.wait),args.mines,
                                                                   indexed_rules=args.rules if indexed else None,
                                                                   region_rules=args.rules,wrapped=args.wrap))
                    elif desktop:
                        from .desktop_grid import DesktopGame
                        port = DesktopGame(args)
                        stack.callback(port.close)
                    else:
                        if sys.platform!="win32":
                            raise Stuck("普通 Chrome 接盘需要 Windows，另可使用 --url。")
                        port = ChromeGame(Sprites.load())
                        stack.callback(port.close)
                        port.attach(max(0,args.wait))
                    port.counter_selector=args.counter_selector
                    port.rules=args.rules
                    port.wrapped=args.wrap
                    emit("capture", source=getattr(port,"name","chrome-canvas"), rules=args.rules,wrapped=args.wrap)
                    if args.sample_tile:
                        print(f"已向 {args.tiles} 保存 {len(args.sample_tile)} 个图块。")
                        return 0
                    frame = settled(port)
                    if args.inspect:
                        rows = visible_rows(frame.board) if frame.board is not None else []
                        emit("inspected",status=frame.status,board=rows,mines_left=frame.board.mines_left if rows else None)
                        print("\n".join(rows) or frame.status)
                        return 0
                    port.controls = controls
                    run_rounds(port, frame, seed, emit, controls=controls, games=args.games,
                               chords=not args.no_chord, blind=args.blind, hybrid=args.hybrid, rules=args.rules,
                               opening=args.opening,no_guess=args.no_guess,strategy=args.strategy,
                               extended_endgame=args.extended_endgame,
                               partition_worlds=args.partition_worlds)
                return 0
            except StopRequested as exc:
                emit("stopped", reason=str(exc))
                return 0
            except (Exception, KeyboardInterrupt) as exc:
                if isinstance(exc, (ReadbackError, Unreadable)):
                    record_failed_grid(port, path, emit)
                message = str(exc) or type(exc).__name__
                emit("stopped", reason=message)
                print(f"停止：{message}", file=sys.stderr)
                return 2
    if args.watch and sys.platform == "win32":
        from .web_monitor import watch
        return watch(work, controls, args.games is not None)
    return work(lambda *_: None)


if __name__ == "__main__":
    raise SystemExit(main())
