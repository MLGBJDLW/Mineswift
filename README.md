# Mineswift

Mineswift 是能接着当前棋盘玩的 Windows 扫雷助手。它从窗口读盘，用数字和剩余雷数证明哪些格子可以开、哪些格子有雷。必须猜时，先由基础模型选格并复核残局。仍无法精确比较时，默认启用的蒸馏模型会估计候选格的整盘赢面。观察窗会显示落子理由，按 **Esc** 可随时接回鼠标。

[下载 v0.3.1 Windows x64 便携包](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.1) · [选择策略和规则](#策略和规则) · [查看专家盘验收](#复现专家盘评测) · [构建当前便携包](#构建-windows-便携包)

## 使用 Mineswift

**从便携包启动。** 在发布页下载 `Mineswift-Windows-x64.zip`，完整解压到空目录，双击其中的 `Mineswift\Mineswift.exe`。Python、模型和运行库随包提供，窗口标题显示版本。需要校验下载内容时，使用同一发布页的 `.zip.sha256` 文件。[v0.3.1 下载](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.1) · [Windows 构建与自检](#构建-windows-便携包)

**从源码启动。** 在 Windows x64 安装 Python 3.14 后，从仓库根目录打开 PowerShell。以下命令使用同一个虚拟环境，并采用归档评测的数值依赖版本。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt -c requirements-eval.txt
.\.venv\Scripts\python.exe -m ms.app
```

1. **绑定窗口。** 把棋盘切到前台，点 **识别游戏**。有多个窗口时点选目标，选窗的这次单击只用于绑定。也可粘贴网址，让助手打开游戏专用 Chrome。交还鼠标或退出后，网页仍可继续玩。
2. **核对棋盘。** 在预览中检查行列、数字、旗子和总雷数。自动定位失败时可框选棋盘。截图模式根据盘型取得总雷数，自定义盘可填 `12x18/35`，表示 12 行、18 列、35 雷。遇到陌生图案可在预览中选标签、点格子，样本仅用于本次绑定。经典灰盘可启用 **经典旗雷辅助**。
3. **开始和暂停。** 点 **开始接管**。青色表示确定步，橙色表示猜格，有精确雷率时会显示所选格的含雷概率。点 **交还鼠标** 或按 **Esc** 暂停，手动走几步后可以继续接管。点 **重开** 或按 **R** 开下一局，陌生皮肤可用 **选择重开按钮** 标出位置。

### 策略和规则

| 桌面策略 | 命令行 `--strategy` | 何时换格 |
| --- | --- | --- |
| **蒸馏模型**（默认） | `distilled` | 先用基础权重 `belief_rl.pt` 选格并复核残局。仍需比较时，用第二轮蒸馏权重 `belief_counterfactual.pt` 评估安全开格后的续局胜率。某候选格的预测整盘赢面比原选格高至少 2.5 个百分点才换格。 |
| **基线复核** | `verified` | v0.3.0 的默认策略。使用 `belief_rl.pt`。在至多 40 个未开格、3 至 512 种相容布局的小残局中，若能证明另一格在最优续局下赢得更多，就换格。 |
| **精确残局** | `partition` | 在预算内复用上一步的搜索结果，也能复核封闭区域。命令行可用 `--partition-worlds` 调整整盘布局上限，默认 2,048，可设 2 至 50,000。 |

桌面、命令行和自动续局共用上述默认值。桌面对局日志位于 `%LOCALAPPDATA%\Mineswift\runs\`，命令行日志位于 `reports/web/`。查看 `policy_loaded` 事件的 `weights` 和 `sha256` 可核对本局加载的模型。[便携包默认模型自检](reports/v0.3.1_windows_smoke.json)

- **邻域。** 默认是经典八邻域。游戏若只统计上下左右，选 **上下左右四邻域**（`--rules orthogonal`）。求解、残局复核和猜格特征都按所选邻域计算。历史评测中，基线复核在 256 张四邻域初级盘中赢 251 盘，5 盘输在猜格，确定步失误和停滞均为 0。[四邻域评测](reports/deep_variants.json)
- **首点。** 默认 **自动首点** 优先读取游戏公开的首步规则，识别到 Arbiter 窗口时采用单格安全规则，仍未知时随机选格。明确保证首步开空可选 **首步开空**（`zero`，从四个近角位置选一处），只保证首格安全可选 **首格安全**（`single`，选角格），也可选 **随机首点**（`random`）。这些设置只影响新空盘。两种保护规则各测 1,024 盘，本次均未检出显著的固定开局优势。[首点同种子对照](reports/deep_practical_openings.json)
- **保证无猜。** 只在游戏明确保证从首点起可纯逻辑解完时勾选（`--no-guess`）。中途接管且原首点未知时只做常规推理，找不到可证明的下一步就暂停。
- **容许局部遮挡。** 勾选后（`--partial`），助手把读不清的格保留为未知，只在可见格上执行对所有相容布局都成立的确定步。证据用尽时提示移开遮挡。**色度辅助**（`--chroma`）可用于陌生配色，灰度和色度两路读数一致且达到各自门槛才补认图块。[视觉与执行验收](reports/deep_upgrade_validation.md#p2-规则视觉与鼠标执行)

自动化入口是 `ms.play_web`。例如下面的命令会提示用 **F8** 框选桌面棋盘，读取一张 16×30、99 雷的专家盘后退出。其他盘型应填写自己的行列和总雷数。

```powershell
.\.venv\Scripts\python.exe -m ms.play_web --desktop --shape 16 30 --mines 99 --inspect
.\.venv\Scripts\python.exe -m ms.play_web --help
```

### 初级盘的混合操作

在经典八邻域，桌面默认会记住已证实的雷，比较逐格打开、补旗再双键的操作成本。多个数字共用的旗只计一次，每个手势后重新读盘。手动留下的旗会先被核实。勾选 **盲扫** 可在内存中记雷、逐格打开。命令行可用 `--hybrid` 启用混合操作。[手势规划](ms/chording.py)

### 读盘或点击停住时

截图模式等待连续两帧确认，双键分批展开时会等目标格全部更新。整个等待期间棋盘可读且完全相同，普通左键才会重试一次。重试若有效，本次绑定会沿用较长的按压时间。插旗无反应时程序改为在内存记雷，双键无效时改为逐格打开。

观察窗会列出按键和目标行列。可点 **原图 / 读盘** 查看当时的棋盘，日志与异常帧裁图保存在 `%LOCALAPPDATA%\Mineswift\runs\`，识别失败原因见同目录的 `recognition.jsonl`。minesweeper.online 的截图适配器可定位棋盘上方的笑脸。minesweeperonline.com 的原生成绩弹窗经确认后会记为胜局，重开时关闭弹窗。已有实机记录还覆盖 minesweeper.cn 和 Simon Tatham 的 Windows 版 Mines。

## 复现专家盘评测

基准使用经典八邻域 **16×30、99 雷**。在 480 格中均匀随机选首点，再在首点及其盘内邻格之外均匀布雷。两个策略在同一雷图从同一首点走到终局。下表的基线是升级前冻结的 `VerifiedActor`，候选是两轮训练后冻结的 `DistilledPolicy`。

| 配对专家盘 | 发布基线胜盘 | 蒸馏候选胜盘 | 候选净增 | 精确双侧 McNemar p |
| --- | ---: | ---: | ---: | ---: |
| 开发，4,096 盘 | 2,132 | 2,133 | 1 盘 | 1.000 |
| 最终验收，16,384 盘 | 8,449（51.57%） | 8,456（51.61%） | 7 盘 | 0.692 |

最终胜率差为 **+0.043 个百分点**，配对 bootstrap 的 95% 区间为 **−0.14 至 +0.23 个百分点**。111 盘仅基线赢，118 盘仅候选赢，双方均为零确定步失误、零停滞。差异未达到预设的 p ≤ 0.01，现有对照不足以确认胜率提高。v0.3.1 默认启用这份已评测的蒸馏权重。[复现命令](reports/deep_upgrade_validation.md#重放配对专家盘) · [开发逐盘结果](reports/deep_dev_5810000.json) · [最终逐盘结果](reports/deep_test_5900000.json)

**51.27% → 34.47% 衡量的是同一格的估计雷率。** 在这个小盘例子中，穷举的三种等可能布局只有一种在 B 格有雷，真值始终为 1/3（33.33%）。修复采样权重后，估计值降低，绝对误差从 **17.94** 缩小到 **1.14 个百分点**。上表的整盘胜率另按实际胜局数计算。[采样反例与穷举](reports/p0_upgrade_validation.md#三种布局的单格雷率)

## 视觉与执行验证

| 测量对象 | 本次结果 |
| --- | --- |
| Caldera 控件遮挡的 24 张截图 | 严格整盘读全 0/24。开启局部遮挡后，24/24 张都能给出确定步，共认对 2,672/2,880 格（92.78%），240 个可操作确定格全部经复核。 |
| 原布局隐藏控件后 | 24/24 张逐格全对。 |
| 8 局新 Caldera 游戏连续执行 | 实际开格 176 次、插旗 107 次。6 局推进后暂停，2 局首帧拒读，零踩雷。 |
| 125% 和 150% 缩放下的 48 张截图 | 28 张整盘全对，共确认 5,602 格，已确认格全部正确。 |

92.78% 的分母是截图格数。连续实玩的八局另按各局的执行和暂停记录计数。[视觉与鼠标执行验收](reports/deep_upgrade_validation.md#p2-规则视觉与鼠标执行) · [逐局执行记录](reports/deep_caldera_play.json) · [历次视觉训练与整盘截图](reports/vision_history.md)

## 构建 Windows 便携包

从源码运行可使用 Python 求解器。构建便携包需要 Rust/Cargo 和与 Windows x64 Rust 工具链匹配的链接器。本页发行附件使用 `x86_64-pc-windows-gnu` 构建。完成上面的虚拟环境安装后，从仓库根目录运行下面两条命令。

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\.venv\Scripts\python.exe packaging/build_windows.py --name deep-upgrade --zip
```

构建器从同一份快照编译 Rust 内核、打包 Python 源码与权重，在暂存目录和最终目录分别运行 EXE 自检。可直接启动 `dist/deep-upgrade/Mineswift/Mineswift.exe`，本次构建的记录见 `dist/deep-upgrade/self-test.json`。分发文件是 `release/deep-upgrade/Mineswift-Windows-x64.zip` 和同目录的 `.zip.sha256` 校验文件。若旧包曾报 `cannot import name 'partitions' from 'ms.native'`，将完整 ZIP 解压到新的空目录，启动其中的 EXE。自检会核对桌面默认选项、执行一次蒸馏打分，并检查另外两种策略、两种视觉模型和原生搜索。[校验 ZIP 与运行 EXE 自检](reports/deep_upgrade_validation.md#windows-便携包自检) · [v0.3.1 解压自检](reports/v0.3.1_windows_smoke.json)

## 程序如何做决定

1. **读盘。** 桌面入口从实际像素定位棋盘、数字和旗子，命令行还提供网页可见格子的适配器。点击前检查窗口、目标格与遮挡，盘面已变化就重新计算。[截图读盘](ms/desktop_grid.py) · [实玩入口](ms/play_web.py)
2. **求证。** 将数字写成约束，按分量计数，再用剩余雷数合并各分量和自由格的布局数。确定步需要整数证明。后验抽样按相容整盘布局的权重进行。[求解器](ms/solver.py) · [割点分解](ms/decomposition.py) · [后验抽样](ms/posterior.py)
3. **选格。** 用当前可见的棋盘提出候选。残局复核按点击会揭示的数字和开空范围分支，比较各格在最优后续走法下的可赢布局数。需要蒸馏模型打分时，用该格的精确存活率乘以预测的安全续局胜率，比较整盘赢面。[基线复核](ms/verified_search.py) · [扩展残局](ms/partition_policy.py) · [蒸馏策略](ms/counterfactual.py)

## 训练曲线与独立验证胜率

早期三批专家盘的 **1,611/3,072（52.44%）** 属于带小规模推演的 `RolloutActor`。后来加入精确复核的 `VerifiedActor` 在另一组 16,384 盘赢 **8,442 盘（51.53%）**。这两组都是历史对照。图中画的是原版训练和两次续训，各组的独立验证使用各自的种子。[训练曲线与历史对手](reports/training_history.md#训练曲线与独立验证胜率) · [四批复核记录](reports/terminal_returns.md)

![原版模型训练、两次续训和对应的独立验证胜率](reports/training_progress.png)

## 从零训练与历次评测

| 想查的内容 | 文档 |
| --- | --- |
| P0 至 P3 的设计依据、修正过的假设和实验号段 | [深度升级蓝图](reports/deep_upgrade_blueprint.md) |
| 求解修复、蒸馏训练、开局、视觉、Rust 耗时与复现 | [完整验收报告](reports/deep_upgrade_validation.md) |
| 三解采样反例和首轮扩展残局开发结果 | [P0 阶段记录](reports/p0_upgrade_validation.md) |
| 终局奖励、开局基线、前瞻搜索及早期模型 | [经典策略的训练与历次评测](reports/training_history.md) |
| 为什么即时存活率相同的格子能有不同的终局赢面 | [可穷举的猜格例子](reports/guess_patterns.md) |

## 仓库与发行文件

| 去向 | 文件与用途 |
| --- | --- |
| Git 仓库 · 程序与回归 | `ms/`、`native/`、`packaging/`、`tests/`，包含源码、锁文件、构建脚本和测试棋盘裁图。[Caldera 裁图许可](tests/fixtures/LICENSE-Caldera.txt) |
| Git 仓库 · 实验与复现 | `experiments/`、`reports/`、`models/` 保存实验入口、逐盘报告和运行或复现使用的权重。两轮可重训的合成标签单独归档。[训练标签](data/counterfactual_training.zip) |
| GitHub Releases · 下载 | 每个版本附 Windows x64 便携 ZIP 与对应的 SHA-256 校验文件。[v0.3.1 附件](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.1) |
| 仅本机 | 虚拟环境、Cargo 构建目录、`.nexa/` 临时快照、原始训练轨迹、个人运行日志和 `reports/local/` 试跑结果。`dist/` 和 `release/` 保存本机构建副本。[文件排除规则](.gitignore) |

## 反馈与授权

提交识别或点击问题时，请附程序版本、游戏网址或桌面版本、盘型、系统显示缩放和出错步骤。有裁图或对应日志片段时可一并附上。[提交问题](https://github.com/MLGBJDLW/Mineswift/issues)

项目自有代码采用 MIT 许可证。Windows 便携包中的 Python、PyTorch、OpenCV 等依赖保留各自的许可声明，可在 `_internal/licences/` 和对应组件目录查阅。Rust 依赖的许可按包名和版本存放在 `_internal/licences/rust/`。[MIT 许可证](LICENSE)
