"""Generate the public comparison tables directly from the completed reports."""

import json
from argparse import ArgumentParser
from pathlib import Path

MODES = {"modern": "近角开空", "classic": "首格安全开角", "random": "随机开空"}
NAMES = {
    "distilled": "升级前默认蒸馏模型",
    "candidate": "本轮第一版",
    "hill": "David Hill 标准",
    "large": "David Hill 深搜首批",
    "deep_replication": "David Hill 深搜独立复测",
    "large_all": "David Hill 深搜两组合并",
    "extra_depth": "David Hill 超大搜索",
    "pseq": "PSEQ 原始",
    "pseq_retry": "PSEQ 重试后",
    "logg": "Ed Logg 适配版",
    "groups": "gamescomputersplay",
    "cnn": "esuldin CNN",
    "ddqn": "AlexMGitHub DDQN",
    "mine": "ztxz16 Mine",
    "websweeper": "mrybok WebSweeper",
}


def chance(value):
    return f"{value:.3%}"


def percent_delta(value):
    if value == 0:
        return "0"
    digits = 3 if abs(value) >= 5e-6 else 6
    return f"{value * 100:+.{digits}f}".replace("-", "−").rstrip("0").rstrip(".")


def significance(p):
    return f"{p:.6g}" if p >= 1e-6 else "< 0.000001"


def line(items):
    return "| " + " | ".join(map(str, items)) + " |"


def table(labels, data):
    return "\n".join(
        (line(labels), line(["---"] + ["---:"] * (len(labels) - 1)), *(line(row) for row in data))
    )


def victories(wins, n):
    return f"{wins:,}（{chance(wins / n)}）"


def pair_table(records, *, corrected=False):
    lines = []
    for label, stats in records:
        n = stats["pairs"]
        final, other = stats["candidate_wins"], stats["opponent_wins"]
        lo, hi = stats["ci95_paired_bootstrap"]
        lines.append(
            [
                label,
                f"{n:,}",
                victories(final, n),
                victories(other, n),
                f"{final - other:+,}".replace("-", "−") if final != other else "0",
                percent_delta(stats["delta"]),
                f"{percent_delta(lo)} 至 {percent_delta(hi)}",
                significance(stats["holm_p" if corrected else "p"]),
            ]
        )
    return table(
        [
            "对照",
            "同盘数",
            "新版胜局",
            "对照胜局",
            "净增胜局",
            "差值",
            "95% 区间",
            "Holm 校正 p" if corrected else "原始 p",
        ],
        lines,
    )


def main_body(d, source):
    if d["combined"]["n"] != 3_000_000 or set(d["groups"]) != set(MODES):
        raise ValueError("requires the complete registered protocol")
    blocks = [
        "# Mineswift 0.5.0 同盘成绩表",
        "本表从逐盘评测的汇总文件生成。每场对照的分母是双方共同实跑的棋盘数。所有差值和差值区间均以百分点为单位，正号表示新版领先。评测采用应用默认的深度推演。可选加深残局、无猜生成器和屏幕回放另外列出。",
        "## 专家盘",
    ]
    rows = []
    for mode, label in MODES.items():
        info = d["groups"][mode]["champion"]
        detail = d["details"][mode]["champion"]
        if info["n"] != 1_000_000 or info["unresolved"]:
            raise ValueError("incomplete stratum")
        lo, hi = info["ci95"]
        rows.append(
            [
                label,
                f"{info['wins']:,}",
                chance(info["rate"]),
                f"{chance(lo)} 至 {chance(hi)}",
                f"{detail['won_without_guess']:,}",
                f"{detail['guesses'] / info['n']:.3f}",
            ]
        )
    blocks.extend(
        [
            "每种规则各 100 万局，均为经典八邻域 16×30、99 雷。无猜胜局只计算规定首点之后一次也没有冒险的终局。",
            table(["开局", "胜局", "胜率", "95% 区间", "无猜胜局", "平均猜格次数"], rows),
            f"三种规则等量合计赢 **{d['combined']['wins']:,} / 3,000,000**，胜率 **{chance(d['combined']['rate'])}**。实际网站使用何种开局会影响用户自己的成绩。",
            "## 事先锁定的三项主检验",
            "确认集排除了第二次锁定前可能看过累计成绩的 30 万局近角开空盘。面对深搜配置，主检验只使用独立复测的 30 万局。三项统一校正，显著性门槛为 1%。",
            pair_table([(NAMES[k], v) for k, v in d["confirmation"].items()], corrected=True),
        ]
    )
    for k, v in d["confirmation"].items():
        decision = (
            "新版显著领先"
            if v["positive_at_family_1pct"]
            else "对照显著领先"
            if v["holm_p"] <= d["alpha"] and v["delta"] < 0
            else "未达到显著性门槛"
        )
        blocks.append(
            f"与{NAMES[k]}相比，新版独赢 {v['candidate_only']:,} 局，对照独赢 {v['opponent_only']:,} 局。{decision}。"
        )
    blocks.extend(
        [
            "## 所有对照",
            "同一对手的多个配置、子集和重试不能合计为新的独立样本。这张表展示原始 p 值。已计划的推断以主检验为准。",
            pair_table([(name, d["paired"][key]) for key, name in NAMES.items()]),
            "PSEQ 原始及重试后仍未完成的对局分别有 "
            f"{d['paired']['pseq']['opponent_unresolved_as_win']:,} 和 {d['paired']['pseq_retry']['opponent_unresolved_as_win']:,} 局，表中均按对方获胜给分。超大搜索的样本是深搜复测的一部分。不同程序的单步耗时和资源预算不同。",
            "补充比较的两项合并检验单独做 Holm 校正。"
            + "，".join(
                f"{NAMES[k]} 的校正 p {significance(d['paired'][k]['holm_p'])}"
                for k in ("mine", "websweeper")
            )
            + "。",
        ]
    )
    for mode, label in MODES.items():
        group = d["groups"][mode]
        blocks.extend(
            [
                "### " + label,
                pair_table(
                    [
                        (name, group["paired"][key])
                        for key, name in NAMES.items()
                        if key in group["paired"]
                    ]
                ),
            ]
        )
    blocks.extend(
        [
            "## 胜负出现在第几次猜格",
            "下表以走到这一步的棋盘为分母。每栏是该次踩雷局数 / 实际到达局数。一局可能出现在多行。",
        ]
    )
    data = []
    for number in range(1, 11):
        row = [number]
        for key in MODES:
            item = d["details"][key]["champion"]["guess_table"]["first_ten_guesses"][str(number)]
            row.append(f"{item['hit']:,} / {item['reached']:,}")
        data.append(row)
    blocks.append(table(["猜格序号", *MODES.values()], data))
    rows = []
    for key, label in MODES.items():
        detail = d["details"][key]["champion"]
        rows.append(
            [
                label,
                *[
                    f"{detail[k]:,}"
                    for k in (
                        "changed",
                        "full_recalculations",
                        "native_limits",
                        "policy_fallbacks",
                        "audited",
                    )
                ],
            ]
        )
    blocks.extend(
        [
            "## 运行核验",
            "选点变化计整局。原生内核达到限额的棋盘通过应用策略重新计算。后备策略列计调用次数，抽检列计额外从头复玩的棋盘数。",
            table(["开局", "选点变化", "变化后整局复核", "原生达到限额", "后备策略", "抽检"], rows),
            "## 其他盘型和开关",
        ]
    )
    small = source("shapes")
    extra = source("extra-sizes")
    rows = [("多盘型合计", small["specialist"])]
    rows.extend(
        (label, small["families"][k])
        for k, label in [
            ("classic", "小型经典盘"),
            ("orthogonal", "四邻域"),
            ("hexagonal", "六边形"),
            ("triangular", "共顶点三角形"),
        ]
    )
    rows.extend(
        [
            (f"{label} 首批", small["boards"][k]["paired"])
            for k, label in [("large", "24×32 / 132"), ("portrait", "30×16 / 99")]
        ]
    )
    rows.extend(
        [
            (f"{label} 复测", extra["profiles"][k]["comparison"])
            for k, label in [("large", "24×32 / 132"), ("portrait", "30×16 / 99")]
        ]
    )
    blocks.extend(
        [
            "普通盘型以升级前的默认策略为对照。多盘型合计包含表中四个小型盘族。其他两种大盘的首批和复测使用不同的种子。",
            pair_table(rows),
        ]
    )
    uniform = source("wrap-uniform")
    extended = source("extended-endgame")
    if extended["signature"]["pilot"] or extended["signature"]["model"] != d["freeze"]["weights"]:
        raise ValueError("invalid optional experiment")
    detail = extended["combined"]
    blocks.extend(
        [
            "环绕盘采用固定首点保护范围以外均匀布雷，与同一邻域的全盘最低雷率策略比较。加深残局以正常的深度推演为对照，单独使用另一组专家盘。这两组的对手不同。",
            pair_table(
                [
                    ("环绕盘最低雷率", uniform["total_vs_minimum_risk"]),
                    ("默认深度推演", detail["paired"]),
                ]
            ),
            f"加深残局改变了 {detail['changed_games']:,} 局的选点。全局最优值证明 {detail['search'].get('optimal', 0):,} 次，完整比较两格的局部证明 {detail['search'].get('pair', 0):,} 次。额外预算用尽时保留原选择，未删去任何一局。",
        ]
    )
    certified = sum(v["solved"] for v in source("generated-logic")["counts"].values())
    torus = sum(v["model"]["won"] for v in source("wrap-logic")["counts"].values())
    other = source("logic-only")["results"]
    done = sum(v.get("solved", 0) for v in other.values())
    missing = sum(v.get("generator_limit", 0) for v in other.values())
    blocks.extend(
        [
            "## 无猜生成器",
            f"按所选邻接表调用独立生成器的 {certified:,} 个平面盘、{torus:,} 个环绕盘，以及 Caldera 认证的 {done:,} 盘，均不需要猜格。Caldera 另有 {missing:,} 次请求没能生成认证盘。生成器测试不混入专家盘胜率。",
            "[评测方案](protocol.md) · [程序和版本](references.md) · [复现方法](reproduce.md) · [逐盘结果](final.csv.gz) · [完整统计](final.json) · [屏幕回放](vision.md)",
        ]
    )
    return "\n\n".join(blocks) + "\n"


def run(folder):
    def read(stem):
        return json.loads((folder / (stem + ".json")).read_bytes())

    result = main_body(read("final"), read)
    (folder / "scorecard.md").write_text(result, encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
