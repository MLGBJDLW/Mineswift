# Mineswift

Mineswift 是能接着当前棋盘玩的 Windows 扫雷助手。0.5.0 默认使用**深度推演**。它先结合数字和剩余雷数找出确定步。必须猜时，它在同一批相容雷图上试走多个候选，用训练过的网络比较整盘赢面。观察窗显示当前猜格的踩雷率和选点理由，按 **Esc** 可交还鼠标。

[下载 Windows x64 便携包](https://github.com/MLGBJDLW/Mineswift/releases/download/v0.5.0/Mineswift-Windows-x64.zip) · [版本说明](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.5.0) · [选择策略和规则](#策略和规则) · [专家盘验收](#复现专家盘评测) · [读盘和实际输入](reports/v05/vision.md)

## 使用 Mineswift

**从便携包启动。** 将 [v0.5.0 的 ZIP](https://github.com/MLGBJDLW/Mineswift/releases/download/v0.5.0/Mineswift-Windows-x64.zip) 完整解压到空目录，双击 `Mineswift\Mineswift.exe`。保留同目录的 `_internal` 目录，里面有 Python、模型和运行库。窗口标题应显示 0.5.0。使用网址直连时还需安装 Chrome。本机已构建过的项目可直接打开 `dist\frontier-v05\Mineswift\Mineswift.exe`。[SHA-256 校验文件](https://github.com/MLGBJDLW/Mineswift/releases/download/v0.5.0/Mineswift-Windows-x64.zip.sha256) · [解压自检记录](reports/v05/windows.json) · [从源码构建](#构建-windows-便携包)

**从源码启动。** 在 Windows x64 安装 Python 3.14、Rust 和与工具链匹配的链接器后，从仓库根目录打开 PowerShell。最后的 `./native` 会编译推演内核。源码方式若只安装 Python 依赖，程序可运行后备策略，无法复现本轮模型成绩。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt -c requirements-eval.txt ./native
.\.venv\Scripts\python.exe -m ms.app
```

1. **绑定窗口。** 把棋盘切到前台，点 **识别游戏**。有多个窗口时点选目标，选窗的这次单击只用于绑定。也可粘贴网址，让助手打开游戏专用 Chrome。助手优先从该标签的可见网页格子或已适配画布读盘，无法识别时用窗口截图校准。交还鼠标或退出后，网页仍可继续玩。
2. **核对棋盘。** 在预览中检查行列、数字、旗子和总雷数。自动定位失败时可框选棋盘。截图模式根据盘型取得总雷数，自定义盘可填 `12x18/35`，表示 12 行、18 列、35 雷。遇到陌生图案可在预览中选标签、点格子，样本仅用于本次绑定。经典灰盘可启用 **经典旗雷辅助**。
3. **开始和暂停。** 点 **开始接管**。青色表示确定步，橙色表示猜格，有精确雷率时会显示所选格的含雷概率。点 **交还鼠标** 或按 **Esc** 暂停，手动走几步后可以继续接管。点 **重开** 或按 **R** 开下一局，陌生皮肤可用 **选择重开按钮** 标出位置。

### 策略和规则

| 桌面策略 | 命令行 `--strategy` | 如何选格 |
| --- | --- | --- |
| **深度推演**（默认） | `frontier` | 专家盘用 23 个网络分轮比较候选，每个保留候选最多模拟 512 个相容布局。再核对残局、无法区分的互换结构和配对风险上界。 |
| **深度＋残局** | `frontier --extended-endgame` | 在同一深度模型上追加搜索，覆盖至多 64 个未知格、65,536 种相容布局。只有两格的最优续局胜数都已算清且另一格严格占优时才换格。复杂局面耗时更长。 |
| **快速推演** | `frontier-fast` | 保留整数计数、首轮网络和小残局搜索，省去分轮续局模拟。 |
| **蒸馏模型** | `distilled` | 先用基础权重 `belief_rl.pt` 选格并复核残局。仍需比较时，用第二轮蒸馏权重 `belief_counterfactual.pt` 评估安全开格后的续局胜率。某候选格的预测整盘赢面比原选格高至少 2.5 个百分点才换格。 |
| **基线复核** | `verified` | v0.3.0 的默认策略。使用 `belief_rl.pt`。在至多 40 个未开格、3 至 512 种相容布局的小残局中，若能证明另一格在最优续局下赢得更多，就换格。 |
| **精确残局** | `partition` | 在预算内复用上一步的搜索结果，也能复核封闭区域。命令行可用 `--partition-worlds` 调整整盘布局上限，默认 2,048，可设 2 至 50,000。 |
| **第三轮蒸馏** | `stage3` | 使用 30,000 个独立局面训练的新权重，按未开格数使用 0.8～1.069 个百分点的换步门槛，并复核封闭分量及至多 15,000 个相容布局的整盘残局。[训练与独立验收](reports/all_stages_upgrade.md) |

桌面、命令行和自动续局共用上述默认值。最多 256 格的经典盘以及四邻域、六边形、三角形盘使用 15 个网络的多盘型模型。原生推演最多支持 1,024 格，超过上限时转入后备策略。日志的 `policy_loaded` 事件记录模型名、SHA-256 和额外搜索选项，猜格事件会标明是否回退。[模型原理和训练](reports/v05/model.md)

- **邻域。** 默认是经典八邻域。游戏若只统计上下左右，选 **上下左右四邻域**（`--rules orthogonal`）。求解、残局复核和猜格特征都按所选邻域计算。历史评测中，基线复核在 256 张四邻域初级盘中赢 251 盘，5 盘输在猜格，确定步失误和停滞均为 0。[四邻域评测](reports/deep_variants.json)
- **首点。** 最好按游戏实际设置选择。首点保证连同邻格开空时选 **首步开空**（`zero`），经典专家盘距两边各三格，8×8、9×9 初级和 16×16 中级距两边各两格。只保护首格时选 **首格安全**（`single`），从角格开始。**自动首点** 优先读取公开规则，Arbiter 采用单格安全规则。未声明时，已测试的常用盘型先按开空定式选点。同次接管若观察到首格带数字或踩雷，后续同规格盘改开角格。未知规格均匀随机选格。选点策略不会改变游戏的安全保护规则。[开局实测](reports/v05/openings.json)
- **换角和随机。** **首格安全＋换角**（`single-table`）会在经典专家盘仅翻出一个角格 1 或 2 时使用换角定式。**随机首点**（`random`）均匀选格。[历史角格次步对照](reports/stage3_second_move.json)
- **异形和滚动网页。** 可选六边形（`--rules hexagonal`）、共顶点三角形（`--rules triangular`）的不同朝向或滚动棋盘（`--scroll-grid`）。异形盘需要行列和总雷数。支持有轮廓的桌面截图、带公开格面状态的 SVG 图形和已编号网页格子。滚动拼接需要公开行列编号。
- **环绕盘。** 只在游戏确实上下相连、左右相连时选名称带“环绕”的盘型或加 `--wrap`。程序核对跨边界的双向邻接。交错方向和尺寸不能拼接时拒绝落子。环绕模式均匀选首点、逐格输入，支持深度、深度＋残局和快速推演。[环绕规则实测](reports/v05/wrap-uniform.json)
- **保证无猜。** 只在游戏明确保证从首点起可纯逻辑解完时勾选（`--no-guess`）。中途接管且原首点未知时只做常规推理，找不到可证明的下一步就暂停。
- **容许局部遮挡。** 勾选后（`--partial`），助手把读不清的格保留为未知，只在可见格上执行对所有相容布局都成立的确定步。证据用尽时提示移开遮挡。**色度辅助**（`--chroma`）可用于陌生配色，灰度和色度两路读数一致且达到各自门槛才补认图块。[视觉与执行验收](reports/deep_upgrade_validation.md#p2-规则视觉与鼠标执行)

命令行入口是 `ms.play_web`。第一条命令用 **F8** 框选 16×30、99 雷的专家盘，只读图后退出。第二条会实际接管鼠标，适用于首步保证开空的游戏。其他盘型请使用对应的行列数和总雷数。

```powershell
.\.venv\Scripts\python.exe -m ms.play_web --desktop --shape 16 30 --mines 99 --inspect
.\.venv\Scripts\python.exe -m ms.play_web --desktop --shape 16 30 --mines 99 --opening zero --extended-endgame --watch
.\.venv\Scripts\python.exe -m ms.play_web --help
```

### 查看自己的实战胜率

每次接管分别显示从首步开始和中途接盘的战绩。已结束的棋盘、重复等待画面和只做识别的操作不会计胜。已实际落子后被打断或手动重开的棋盘单列为未完成。桌面日志位于 `%LOCALAPPDATA%\Mineswift\runs\`，命令行日志位于 `reports/web/`。以下命令只读取本机日志，按尺寸、规则、开局方式和实际模型分组。`rate` 是完赛局中的胜率，`wins_per_start` 的分母还包括已落子但未完成的局。

```powershell
.\.venv\Scripts\python.exe -m ms.session_results
.\.venv\Scripts\python.exe -m ms.session_results reports/web
```

想知道旧日志中的最后一次猜格有没有更好的走法，可以运行下面的复盘命令。它只用当时可见的线索，先把所有旗子当成未证实的标记，再重新推理。在能穷举的残局中，命令会列出原选点和新选点各自可赢的布局数。两者打平意味着换格没有提高该局面的理论赢面。复盘无法得知另一种走法在那张实际雷图上的结果。

```powershell
.\.venv\Scripts\python.exe -m experiments.review_losses --extended-endgame
```

### 初级盘的混合操作

在经典八邻域，桌面默认会记住已证实的雷，比较逐格打开与补旗再双键的操作成本。手动留下的旗会先被核实，补旗后也要读回确认。对同一轮证明安全的多格，助手在批次开始前核对整盘，逐个检查落点并跳过已经连开的格子，最后等到两帧一致才继续求解。勾选 **盲扫** 可在内存中记雷，用左键打开安全格。命令行可用 `--hybrid` 启用混合操作。[手势规划](ms/chording.py) · [专家盘交互验证](reports/stage1_interaction.md)

### 读盘或点击停住时

截图模式等待连续两帧确认，双键分批展开时会等目标格全部更新。整个等待期间棋盘可读且完全相同，普通左键才会重试一次。重试若有效，本次绑定会沿用较长的按压时间。插旗无反应时程序改为在内存记雷，双键无效时改为逐格打开。

观察窗会列出按键和目标行列。可点 **原图 / 读盘** 查看当时的棋盘，日志与异常帧裁图保存在 `%LOCALAPPDATA%\Mineswift\runs\`，识别失败原因见同目录的 `recognition.jsonl`。minesweeper.online 的截图适配器可定位棋盘上方的笑脸。minesweeperonline.com 的原生成绩弹窗经确认后会记为胜局，重开时关闭弹窗。已有实机记录还覆盖 minesweeper.cn 和 Simon Tatham 的 Windows 版 Mines。

## 复现专家盘评测

0.5.0 使用经典八邻域 **16×30、99 雷**。首步近角开空、首格安全开角、首步随机开空分别评测，每张雷图和首点在所有参赛程序之间固定。只统计实际到达终局的输赢。常规随机局、生成器保证无猜的局、模拟器决策和屏幕操作各自报告。[同盘方案](reports/v05/protocol.md) · [公开对手与适配方法](reports/v05/references.md) · [模型训练](reports/v05/model.md)

从已装好原生内核的环境运行以下命令，可核验 6,144 份开发回放，再从每种开局各抽 16 局，通过应用默认策略逐步复玩，逐次对照猜格坐标和终局。这批开发局不计入正式胜率。大样本的同盘对照仍在运行，完整结果复核后单独更新。[完整复现方法](reports/v05/reproduce.md)

```powershell
.\.venv\Scripts\python.exe -m experiments.verify_play --per-rule 16
```

### 早期模型对照

以下历史基准在 480 格中均匀随机选首点，再在首点及其盘内邻格之外均匀布雷。两个策略在同一雷图从同一首点走到终局。第三轮蒸馏在 16,384 盘新种子上赢 8,479 盘（51.75%），当时的默认策略赢 8,510 盘（51.94%）。两者均无确定步失误或停滞，配对 p 为 0.227113，当时继续采用 `distilled`。[三阶段验收](reports/all_stages_upgrade.md) · [第三轮最终结果](reports/stage3_final.json)

下表是 v0.3.1 的历史验收。基线为 `VerifiedActor`，候选为两轮训练后冻结的 `DistilledPolicy`。

| 配对专家盘 | 发布基线胜盘 | 蒸馏候选胜盘 | 候选净增 | 精确双侧 McNemar p |
| --- | ---: | ---: | ---: | ---: |
| 开发，4,096 盘 | 2,132 | 2,133 | 1 盘 | 1.000 |
| 最终验收，16,384 盘 | 8,449（51.57%） | 8,456（51.61%） | 7 盘 | 0.692 |

最终胜率差为 **+0.043 个百分点**，配对 bootstrap 的 95% 区间为 **−0.14 至 +0.23 个百分点**。111 盘仅基线赢，118 盘仅候选赢，双方均为零确定步失误、零停滞。差异未达到预设的 p ≤ 0.01，现有对照不足以确认胜率提高。v0.3.1 默认启用这份已评测的蒸馏权重。[复现命令](reports/deep_upgrade_validation.md#重放配对专家盘) · [开发逐盘结果](reports/deep_dev_5810000.json) · [最终逐盘结果](reports/deep_test_5900000.json)

**51.27% → 34.47% 衡量的是同一格的估计雷率。** 在这个小盘例子中，穷举的三种等可能布局只有一种在 B 格有雷，真值始终为 1/3（33.33%）。修复采样权重后，估计值降低，绝对误差从 **17.94** 缩小到 **1.14 个百分点**。上表的整盘胜率另按实际胜局数计算。[采样反例与穷举](reports/p0_upgrade_validation.md#三种布局的单格雷率)

## 视觉与执行验证

0.5.0 在 1,104 个带标签的矩形画面中读对 238,200 格，含 1,265 个 7 和 999 个 8。另有 136 局从合法 7 和 8 开始的本地 Chrome 对局全部走到终局。陌生皮肤、遮挡、低对比度和极小的独立图块仍可能引起拒读或误读。遇到不确定的数字，程序先尝试从全盘约束核实，或先走与它无关的确定步，证据不够时暂停。[本轮分项结果与局限](reports/v05/vision.md)

### 旧版视觉记录

以下是此前三个阶段的记录，保留用于追踪批量落子、陌生皮肤、网页识别和鼠标执行的变化。[三个阶段的升级验收](reports/all_stages_upgrade.md)

| 测量对象 | 回归或实玩结果 |
| --- | --- |
| 陌生独立游戏及新皮肤 | 整盘全对 34/36 和 117/128，已读格错认均为 0。[三阶段视觉回归](reports/stage2_vision.json) |
| Caldera 控件遮挡的 24 张截图 | 严格整盘读全 0/24。开启局部遮挡后，24/24 张都能给出确定步，共认对 2,672/2,880 格（92.78%），240 个可操作确定格全部经复核。 |
| 原布局隐藏控件后 | 24/24 张逐格全对。 |
| 8 局新 Caldera 游戏连续执行 | 实际开格 176 次、插旗 107 次。6 局推进后暂停，2 局首帧拒读，零踩雷。 |
| 125% 和 150% 缩放下的 48 张截图 | 28 张整盘全对，共确认 5,602 格，已确认格全部正确。 |

92.78% 的分母是截图格数。连续实玩的八局另按各局的执行和暂停记录计数。[视觉与鼠标执行验收](reports/deep_upgrade_validation.md#p2-规则视觉与鼠标执行) · [逐局执行记录](reports/deep_caldera_play.json) · [历次视觉训练与整盘截图](reports/vision_history.md)

## 构建 Windows 便携包

从源码运行可使用 Python 求解器。构建便携包需要 Rust/Cargo 和与 Windows x64 Rust 工具链匹配的链接器。本页发行附件使用 `x86_64-pc-windows-gnu` 构建。完成上面的虚拟环境安装后，从仓库根目录运行下面两条命令。

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\.venv\Scripts\python.exe packaging/build_windows.py --name frontier-v05 --zip
.\.venv\Scripts\python.exe packaging/verify_windows.py
```

构建器从同一份快照编译 Rust 内核、打包 Python 源码与权重，在暂存目录和最终目录分别运行 EXE 自检。自检覆盖六种基础策略、可选加深搜索、普通和环绕邻域、数字和符号模型、桌面默认值，并在含 4,686 种相容布局的公开残局上核对完整搜索的答案。最后一条命令解压本地构建的 ZIP，逐文件对照安装目录，再启动解压后的程序自检。便携包附有中文使用说明。[构建时验证](packaging/windows_entry.py) · [解压校验](packaging/verify_windows.py)

## 程序如何做决定

1. **读盘。** 窗口模式从屏幕像素定位棋盘、数字和旗子。桌面网址入口和命令行也支持读取网页上显示的格子。点击前检查目标与遮挡，读回时根据该窗口最近的响应时间调整采样间隔。[截图读盘](ms/desktop_grid.py) · [实玩入口](ms/play_web.py)
2. **求证。** 将数字写成约束，按分量计数，再用剩余雷数合并各分量和自由格的布局数。确定步需要整数证明。后验抽样按相容整盘布局的权重进行。[求解器](ms/solver.py) · [割点分解](ms/decomposition.py) · [后验抽样](ms/posterior.py)
3. **选格。** 用可见局面提出候选，比较精确存活率与安全打开后获胜的条件概率。残局复核按各个可能数字和后续确定步分支。两格都算完才能用可赢布局数作比较，提前中断的分支永远不能充当最优性证明。[深度推演](ms/frontier.py) · [附加残局](ms/extended_endgame.py) · [历史蒸馏策略](ms/counterfactual.py)

## 训练曲线与独立验证胜率

早期三批专家盘的 **1,611/3,072（52.44%）** 属于带小规模推演的 `RolloutActor`。后来加入精确复核的 `VerifiedActor` 在另一组 16,384 盘赢 **8,442 盘（51.53%）**。这两组都是历史对照。图中画的是原版训练和两次续训，各组的独立验证使用各自的种子。[训练曲线与历史对手](reports/training_history.md#训练曲线与独立验证胜率) · [四批复核记录](reports/terminal_returns.md)

![原版模型训练、两次续训和对应的独立验证胜率](reports/training_progress.png)

## 从零训练与历次评测

| 想查的内容 | 文档 |
| --- | --- |
| 0.5.0 的 56 万局训练、23 个专家网络和 15 个多盘型网络 | [训练与模型结构](reports/v05/model.md) |
| 0.5.0 的同盘对手、确认集和判定门槛 | [评测协议](reports/v05/protocol.md) · [对手版本](reports/v05/references.md) |
| 0.5.0 的颜色、数字、缩放和高数字连续输入回归 | [视觉与执行](reports/v05/vision.md) |
| P0 至 P3 的设计依据、修正过的假设和实验号段 | [深度升级蓝图](reports/deep_upgrade_blueprint.md) |
| 求解修复、蒸馏训练、开局、视觉、Rust 耗时与复现 | [完整验收报告](reports/deep_upgrade_validation.md) |
| 三解采样反例和首轮扩展残局开发结果 | [P0 阶段记录](reports/p0_upgrade_validation.md) |
| 终局奖励、开局基线、前瞻搜索及早期模型 | [经典策略的训练与历次评测](reports/training_history.md) |
| 为什么即时存活率相同的格子能有不同的终局赢面 | [可穷举的猜格例子](reports/guess_patterns.md) |

## 仓库与发行文件

| 去向 | 文件与用途 |
| --- | --- |
| Git 仓库 · 程序与回归 | `ms/`、`native/`、`packaging/`、`tests/`，包含源码、锁文件、构建脚本和测试棋盘裁图。[Caldera 裁图许可](tests/fixtures/LICENSE-Caldera.txt) |
| Git 仓库 · 实验与复现 | `experiments/`、`reports/`、`models/` 保存实验入口、逐盘报告和权重。反事实训练数据可从归档重训。[前两轮标签](data/counterfactual_training.zip) · [第三轮标签](data/stage3_training.zip) |
| GitHub Releases · 下载 | 每个版本附 Windows x64 便携 ZIP 与对应的 SHA-256 校验文件。[v0.5.0 附件](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.5.0) · [历史 v0.3.1](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.1) |
| 仅本机 | 虚拟环境、Cargo 构建目录、`.nexa/` 临时快照、原始训练轨迹、个人运行日志和 `reports/local/` 试跑结果。`dist/` 和 `release/` 保存本机构建副本。[文件排除规则](.gitignore) |

## 反馈与授权

提交识别或点击问题时，请附程序版本、游戏网址或桌面版本、盘型、系统显示缩放和出错步骤。有裁图或对应日志片段时可一并附上。[提交问题](https://github.com/MLGBJDLW/Mineswift/issues)

项目自有代码采用 MIT 许可证。Windows 便携包中的 Python、PyTorch、OpenCV 等依赖保留各自的许可声明，可在 `_internal/licences/` 和对应组件目录查阅。Rust 依赖的许可按包名和版本存放在 `_internal/licences/rust/`。[MIT 许可证](LICENSE)
