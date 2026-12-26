"""A session-level win can only be recorded once, after a real attempt."""

import json

from ms.session_results import Results, caption, summarize


def test_final_board_at_attach_does_not_award_a_win():
    events = []
    report = Results(lambda name, **kw: events.append((name, kw)))
    report("attached", status="won", board=[])
    report("waiting", status="won")
    report("attached", status="playing", board=["###"])
    report("resynced", status="won")
    report("finished", status="won")
    assert not report.snapshot()


def test_fresh_start_resumed_game_and_midgame_restart_are_distinct():
    log = []
    emit = Results(lambda event, **fields: log.append((event, fields)))
    emit("attached", status="playing", board=["###"], mines_left=1)
    emit("decision", action="opening")
    emit("input_sent", button="left", attempt=1)
    emit("finished", status="won")
    emit("waiting", status="won")
    emit("restart_requested")
    emit("restarted")
    emit("attached", status="playing", board=["###"], mines_left=1)
    emit("decision", action="opening")
    emit("input_sent", button="left", attempt=1)
    emit("decision", action="guess")
    emit("input_sent", button="left", attempt=1)
    emit("input_sent", button="left", attempt=2)
    emit("finished", status="lost")
    emit("finished", status="lost")
    emit("attached", status="playing", board=["#F1"], mines_left=0)
    emit("decision", action="unflag")
    emit("input_sent", button="right")
    emit("decision", action="guess")
    emit("input_sent", button="left")
    emit("finished", status="won")
    emit("attached", status="playing", board=["###"], mines_left=1)
    emit("decision", action="opening")
    emit("input_sent", button="left")
    emit("restart_requested")
    stats = emit.snapshot()
    assert stats["fresh"]["won"] == stats["fresh"]["lost"] == 1
    assert stats["fresh"]["guesses"] == stats["fresh"]["no_guess_wins"] == 1
    assert stats["fresh"]["rate"] == 0.5
    assert stats["fresh"]["wins_per_start"] == 1 / 3
    assert stats["fresh"]["restarted"] == 1
    assert stats["resumed"]["won"] == stats["resumed"]["guesses"] == 1
    assert "从首步 1/2 胜" in caption(stats) and "未完成 1 局" in caption(stats)
    # Published snapshots must remain stable as later rounds are played.
    assert next(f for e, f in log if e == "waiting")["session"]["fresh"]["completed"] == 1


def test_session_history_tolerates_truncation_and_keeps_own_play_separate(tmp_path):
    def log(row):
        return json.dumps(dict(zip(("event", "status", "board"), row))) + "\n"

    text = log(["capture"]) + log(["attached", "playing", ["##", "##"]])
    text += '{"event":"decision","action":"opening","opening_rule":"zero"}\n'
    text += '{"event":"input_sent","button":"left"}\n'
    (tmp_path / "partial.jsonl").write_text(text + '{"event":', encoding="utf8")
    (tmp_path / "terminal.jsonl").write_text(
        text + log(["finished", "lost"]) + log(["waiting", "lost"]), encoding="utf8"
    )
    (tmp_path / "recognition.jsonl").write_text("invalid", encoding="utf8")
    output = summarize(tmp_path)
    assert output["logs"] == 2 and output["invalid_lines"] == 1
    (group,) = output["groups"]
    assert group["profile"]["opening"] == "zero"
    assert group["lost"] == group["opening_losses"] == 1
    assert group["unfinished"] == 1
    assert group["rate"] == group["wins_per_start"] == 0
    assert "##" not in json.dumps(output)
