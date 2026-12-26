"""Session win rates from confirmed input and terminal events.

The display and the offline log reader share this accounting. A restart,
an interruption and attaching to a finished board never earn a win.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def totals(records):
    wins = records["won"]
    complete = wins + records["lost"]
    incomplete = records["interrupted"] + records["restarted"]
    return dict(
        won=wins,
        lost=records["lost"],
        completed=complete,
        unfinished=incomplete,
        restarted=records["restarted"],
        interrupted=records["interrupted"],
        rate=wins / complete if complete else None,
        wins_per_start=wins / (complete + incomplete) if complete + incomplete else None,
        no_guess_wins=records["no_guess_wins"],
        guesses=records["guesses"],
        opening_losses=records["opening_losses"],
    )


def caption(score):
    parts = []
    for group, label in (("fresh", "从首步"), ("resumed", "中途接盘")):
        sample = score.get(group, {})
        if sample.get("completed"):
            parts.append(
                f"{label} {sample['won']}/{sample['completed']} 胜（{sample['rate']:.1%}）"
            )
    skipped = sum(value["unfinished"] for value in score.values())
    if skipped:
        parts.append(f"未完成 {skipped} 局")
    return " · ".join(parts)


class Results:
    def __init__(self, emit=None):
        self.emit = emit
        self.entries = defaultdict(Counter)
        self.sink = None
        self.source = {}
        self.pending = None

    def snapshot(self):
        return {k: totals(bucket) for k, bucket in self.entries.items()}

    def __call__(self, event, **data):
        self.record(event, data)
        if event in ("attached", "finished", "waiting", "restart_requested"):
            data["session"] = self.snapshot()
        self.emit(event, **data)

    def settle(self, reason):
        current, self.pending = self.pending, None
        if not current or not current["sent"]:
            return
        group = "fresh" if current["opening"] else "resumed"
        counts = Counter({reason: 1, "guesses": current["guesses"]})
        if reason == "won" and not current["guesses"]:
            counts["no_guess_wins"] = 1
        if reason == "lost" and current.get("last") == "opening":
            counts["opening_losses"] = 1
        self.entries[group].update(counts)
        if self.sink is not None:
            self.sink(group, current["profile"], counts)

    def record(self, event, data):
        if event == "capture":
            self.source = {k: data.get(k) for k in ("source", "rules", "wrapped")}
        elif event == "attached":
            self.settle("interrupted")
            board = data.get("board")
            if not board or data.get("status") != "playing":
                return
            if not isinstance(board, list) or any(
                not isinstance(row, str) or not row or len(row) != len(board[0]) for row in board
            ):
                return
            known_flags = sum(line.count("F") for line in board)
            left = data.get("mines_left")
            profile = dict(
                self.source,
                rows=len(board),
                cols=len(board[0]),
                mines=left + known_flags if isinstance(left, int) else None,
                opening=data.get("opening"),
                no_guess=data.get("no_guess"),
            )
            self.pending = dict(
                profile=profile,
                opening=all(set(row) == {"#"} for row in board),
                sent=False,
                guesses=0,
                action=None,
            )
        elif event == "finished" and data.get("status") in ("won", "lost"):
            self.settle(data["status"])
        elif event in ("stopped", "control_returned", "restart_requested", "restarted"):
            self.settle("restarted" if event.startswith("restart") else "interrupted")
        elif (turn := self.pending) is not None:
            if event == "policy_loaded":
                for k in ("policy", "weights", "sha256", "extended_endgame"):
                    turn["profile"][k] = data.get(k)
            elif event == "decision":
                turn["action"] = data.get("action")
                if turn["action"] == "opening" and "opening_rule" in data:
                    turn["profile"]["opening"] = data["opening_rule"]
            elif event == "input_sent" and data.get("attempt", 1) == 1:
                if not turn["sent"]:
                    turn["opening"] = turn["opening"] and turn["action"] == "opening"
                turn["sent"] = True
                turn["last"] = turn["action"]
                if turn["action"] == "guess" and data.get("button") == "left":
                    turn["guesses"] += 1
            elif event == "resynced" and not turn["sent"]:
                turn["opening"] = False


def summarize(directory):
    """Publish only totals and non-identifying board/model characteristics."""
    grouped = defaultdict(Counter)

    def collect(group, profile, counts):
        key = json.dumps(dict(profile, session_type=group), sort_keys=True)
        grouped[key].update(counts)

    errors = logs = 0
    if not directory.is_dir():
        raise ValueError("找不到对局记录目录。")
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == "recognition.jsonl":
            continue
        score = Results()
        score.sink = collect
        logs += 1
        with path.open(encoding="utf8", errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                        raise ValueError
                    score.record(event["event"], event)
                except (TypeError, ValueError):
                    # A broken stream cannot silently join two games.
                    score.settle("interrupted")
                    errors += 1
        score.settle("interrupted")
    return dict(
        logs=logs,
        invalid_lines=errors,
        groups=[dict(profile=json.loads(k), **totals(v)) for k, v in sorted(grouped.items())],
    )


def main():
    p = argparse.ArgumentParser(
        description="仅从本机日志复核已完成对局的胜率，区分中途接盘、重开及停止。"
    )
    default = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Mineswift" / "runs"
    p.add_argument("directory", type=Path, nargs="?", default=default)
    args = p.parse_args()
    try:
        data = summarize(args.directory)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
