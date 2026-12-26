# 复核 0.5.0 的胜率

## 先检查已记录的结果

从仓库根目录运行命令。环境准备见[使用说明](../../README.md#使用-mineswift)。校验器只需要本项目的依赖、原生扩展和归档。无需下载外部程序。首先检查 6,144 份开发区记录，并抽 48 局逐一复核实际猜格坐标和胜负。

```powershell
python -m experiments.verify_play --per-rule 16
python -m pytest -q tests/test_frontier.py tests/test_refinement.py tests/test_extended_endgame.py tests/test_match_reports.py
```

正式评测的完整归档生成后，在含 `final.json` 和逐盘结果的目录上运行以下命令。

```powershell
python -m experiments.verify_frontier --folder reports/v05 --per-rule 16
```

校验器先按文件摘要、列名、种子顺序、合法状态和各对手的评测范围读取逐盘归档。它会把原先登记的 160 万行逐个与最终归档内的相同棋盘对照，重算胜率差、配对表、置信区间和 Holm 调整后的检验，检查盘型子集及追加样本。然后用应用的默认模型和独立棋盘环境实际复玩抽中的 48 局，核对每局胜负和猜格次数。增加 `--per-rule` 可以扩大复玩规模。核验统计与复跑整套对手程序的计算量相差很大。

`final.csv.gz` 中前两列是规则和种子。结果 1 表示胜，0 表示负，−1 表示对手未完成，−2 表示该对手在这个种子没有安排评测。保守比较中 −1 给对手计胜，−2 不进入分母。最后一列是此版本的猜格次数，不含规定首点。外部程序的选择理由各有定义，不能把其内部的置信标记直接映射成本项目的猜格次数。

## 在新目录从头实跑

以下命令使用空的 `work` 目录。权重和评测输出互相独立，不覆盖程序使用的模型。每个实验目录会记录签名，续跑要保持源码、权重和数值依赖一致。旧的原生编译结果只用于原有实验。跨环境重编译的二进制摘要可能不同，请使用自己的输出目录。

```powershell
python -m experiments.arena.build_frontier work/train work/model --base-only models/frontier.json
python -m experiments.arena.candidate dev work/match --weights work/model/frontier_control.json --jobs 8
python -m experiments.arena.candidate test work/match --weights work/model/frontier_control.json --jobs 8
python -m experiments.arena.candidate extension work/match --weights work/model/frontier_control.json --jobs 8
python -m experiments.arena.champion dev work/match --jobs 3
python -m experiments.arena.champion test work/match --jobs 3
python -m experiments.arena.champion extension work/match --jobs 3
```

`--base-only` 只移除第二版新增的复核设置，神经网络参数不变。它应生成摘要以 `ade2e94c` 开头的控制权重。各阶段先验证 6,144 局开发回放。正式版和第一版用相同顺序的雷图，分片大小为 2,048。每 256 局抽查一局，遇到原生预算限制则通过应用从首步重跑。完整范围见[评测方案](protocol.md)。

下列命令单独评测可选的“深度＋残局”、其他盘型和物理操作路径。普通版与追加搜索版第一次选择不同后，两个分支各自从这个公开局面走到终局。每一局发生分歧时，普通版还要与从头运行的原生策略核对。

```powershell
python -m experiments.arena.review_match work/extra work/extended-endgame.json --n 4096
python -m experiments.arena.size_check work/sizes work/extra-sizes.json --jobs 1
python -m experiments.arena.wrapped_cases uniform work/wrap-uniform.json --n 512
python -m experiments.arena.actuation work/match/champion work/application-proof.json --n 512 --jobs 1
python -m experiments.interaction_benchmark --games 24 --seed 6600000 --out work/expert-browser.json
```

Chrome 回放需要本机安装 Chrome 和 Playwright。测试环境在本机渲染公开格面，点击通过浏览器发出。终局由独立的模拟环境验证。对局不发往真实的在线排行榜。

## 外部参照如何复现

先按[对手清单](references.md)所列的提交号取得各自的干净源码。示例把它们放在 `extern` 下。Windows 实测使用 JDK 21、GCC、Node 24。运行外部网络还需要相应的 PyTorch、NumPy 和 HDF5 支持。源码、已编译的外部程序和外部权重不随应用分发。

```powershell
python -m experiments.arena.hill extern/hill work/match --jobs 6
python -m experiments.arena.hill extern/hill work/match --jobs 6 --extension
python -m experiments.arena.hill extern/hill work/match --jobs 4 --large --batch 4096
python -m experiments.arena.hill extern/hill work/match --jobs 4 --large --batch 4096 --extension
python -m experiments.arena.replicate extern/hill work/match --jobs 5 --batch 5000
python -m experiments.arena.replicate extern/hill work/match --jobs 2 --batch 512 --extended --limit 2048
python -m experiments.arena.logg extern/logg work/match
python -m experiments.arena.groups extern/groups work/match
python -m experiments.arena.neural extern work/match --batch 192 --device cuda
python -m experiments.arena.public_peers mine extern/mine work/match/additional
python -m experiments.arena.public_peers websweeper extern/websweeper work/match/additional
```

神经网络适配器从 `extern/cnn-src`、`extern/ddqn-src` 的 Git 对象读取指定文件。针对 C++ 的极慢局面，可用 `python -m experiments.arena.peer_resume extern/mine work/match/additional --timeout 900` 继续原来的分片，保持原始二进制不变。若仍有超时，追加 `--retry` 并增加时间。所有完成的轨迹都必须经独立回放。

早期默认蒸馏策略的精确重跑需要升级前的本机快照，包括 `ms`、`models` 以及顶层的 `_mineswift_core.pyd`。PSEQ 需要按原项目构建的本机 Python 模块。两者的来源和摘要均记录在原始评测清单中。PSEQ 的原记录保留，重试结果另计。下面的命令使用示意目录，快照及外部二进制不包含在公开仓库内。

```powershell
python -m experiments.arena.distilled extern/previous work/match --jobs 5
python -m experiments.arena.bounded_pseq extern/pseq/mscore.pyd work/match --memory 2048 --timeout 60
python -m experiments.arena.recheck work/match extern/pseq/mscore.pyd --memory 4096 --timeout 180
python -m experiments.arena.compare work/match work/registered.json work/registered.csv.gz
python -m experiments.arena.final_report work/match work/registered.json work/final.json --extended 2048
```

不同处理器可能造成浮点平局、超时和重试结果的差别。原始统计应以随报告保存的逐盘结果为准。模型若改变，从新目录开始评测，保留原始对照。
