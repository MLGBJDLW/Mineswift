# 完整蓝图实施与验收

开发与最终评测均使用经典八邻域 16×30、99 雷、均匀随机首点、首点及盘内邻格安全。每个种子两方共享同一雷图与首点。基线是提交 `62652b2950563ffc431e1106284bc8fa044530e1` 的 `VerifiedActor` 和 `belief_rl.pt`。候选是启用扩展残局和条件胜率网络的 `DistilledPolicy`。[桌面使用说明](../README.md#策略和规则) · [设计与核验](deep_upgrade_blueprint.md)

| 用途 | 半开种子区间 | 固定设置 |
| --- | --- | --- |
| 第一代教师 | [5000000, 5000512) | 每盘最多一个局面，每局面 64 个公共后验样本 |
| 第二代教师 | [5010000, 5010512) | 使用第一代网络重新走完分支 |
| 开发评测 | [5810000, 5814096) | 4096 张配对专家盘 |
| 最终验收 | [5900000, 5916384) | 连续四批各 4096 张，同一冻结候选 |

条件胜率网络使用四块 D₂ 残差网络。换步要求预测赢面至少提高 0.025。v0.3.0 按胜率提升采用候选模型的预设条件为最终净胜率为正、精确双侧 McNemar p ≤ 0.01、零逻辑损失及零停滞。报告配对 bootstrap 的 95% 区间。最终集仅用于验收。

## 整盘胜率与发布决定

| 同盘同首点专家盘 | 基线胜盘 | 候选胜盘 | 仅基线获胜 | 仅候选获胜 | 候选净变化 | 配对 bootstrap 95% 区间 | 精确双侧 p |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 开发 4,096 盘 | 2,132 | 2,133 | 26 | 27 | +0.024 个百分点 | −0.32 至 +0.37 个百分点 | 1.000000 |
| 最终 16,384 盘 | 8,449 | 8,456 | 111 | 118 | +0.043 个百分点 | −0.14 至 +0.23 个百分点 | 0.691833 |

最终胜率为基线 51.5686%、候选 51.6113%。四个连续批次的胜盘差依次为 +10、−4、0、+1。双方在开发集和最终集的逻辑损失、停滞、计数降级均为 0。候选在最终集中做了 28,958 次条件赢面比较，执行 1,321 次神经网络换步。胜率差未达到预设显著性门槛。v0.3.0 默认使用 VerifiedActor，手动选择「蒸馏候选」即可运行冻结模型。[开发逐盘记录](deep_dev_5810000.json) · [最终逐盘记录](deep_test_5900000.json)

v0.3.1 将同一冻结模型设为桌面和命令行的默认猜格模型，基线可在界面选择「基线复核」。通过默认入口重放开发集的前 64 张专家盘，胜负、步数、计数降级、117 次条件比较与 8 次换格均与候选逐盘档案一致。11 个归档残局的目标格、精确赢局数及雷率也通过复核。[默认入口重放](../experiments/verify_release.py) · [发行包自检](v0.3.1_windows_smoke.json)

采样反例中的 51.27% 与 34.47% 是对**同一格**含雷概率的两次估计。穷举三种等可能布局，仅一种在该格有雷，故真值始终为 1/3。修复后估计值降低，绝对误差从 17.94 缩小到 1.14 个百分点。整盘胜率的分母则是上表的完整对局数。[三种布局与采样误差](p0_upgrade_validation.md#三种布局的单格雷率)

## P0 求解与残局

- 在严格解析线索、子集相减和确定值传播后，使用任意精度整数进行等价的有理数域消元。二进制上下界和公约数用于检出矛盾或确定变量。超出小规模回溯预算后，按割点的两个取值分解，连接各子问题的用雷直方图与逐格计数。按层轮廓 DP 同时支持大整数计数和给定用雷数下的精确反排名。公开后验按完整余盘的整数质量抽签。[约束计数](../ms/solver.py) · [割点分解](../ms/decomposition.py) · [后验抽样](../ms/posterior.py)
- 根搜索只合并同时保持棋盘、邻域和全部布局的几何对称动作。普通残局树与复核入口都支持分支损失截断。对只产生一种存活观测的风险格延后搜索，跨回合缓存按实际新数字重新筛选。固定雷数的封闭口袋可独立求值。变雷数口袋在每个公开观测分支上重复计算全局总雷数的可行质量，全局乘积无需展开。耦合搜索仍然受工作预算约束，最坏耗时取决于观测树大小。[复核](../ms/verified_search.py) · [持久化策略](../ms/partition_policy.py) · [耦合搜索](../ms/coupled_search.py)
- 小棋盘穷举按动作核对终局得分，包含根对称、可变雷数、重新观察、剪枝阈值和四邻域。70 格取 35 雷的计数及单格分子按大整数核对，割点用例对每个票号逐一反解并比较完整解集。[精确回归](../tests/test_endgame.py) · [升级回归](../tests/test_deep_upgrade.py)

## P1 训练与消融

两轮各使用 512 个互斥训练种子，分别保留 210 和 206 个有竞争候选的公开局面。共 416 个局面，每局面 64 个共用后验样本，共走完 118,953 条候选安全后的续局。模型输入包含 11 个平面，覆盖精确开空率、安全点击的数字熵和一步进展率、几何位置、分量大小及条件用雷方差。动作赢面使用精确存活率乘网络预测的续局条件胜率。预测雷率为零或一的确定步继续使用整数证明。[模型与特征](../ms/counterfactual.py) · [训练器](../experiments/counterfactual.py) · [训练指标](../models/belief_counterfactual.json)

在单独的架构消融中，333 个局面用于拟合，83 个局面用于验证。三个模型从头训练，12 轮使用相同的样本、优化器和更新次数。D₂ 残差网络 43,561 参数，验证损失 0.70278。六轮正交/对角 Cell–Clue 消息传递网络 42,909 参数，损失 0.70296。逐格对照网络 625 参数，损失 0.70343。三者对候选赢面的平均绝对误差分别为 0.1162、0.1202、0.1155。该消融衡量标签拟合，网络发布以独立整盘检验为准。[同预算消融](deep_architecture_ablation.json)

两轮蒸馏的公开局面、候选和逐候选安全/获胜计数都保存在压缩包中。在同一环境从其对应的两批标签重训，复现了冻结权重的完整 SHA-256 `22ba3cee481738adb14b5f78818b57e881ffaba6726653879607734c4c8d0bb0`。[训练标签](../data/counterfactual_training.zip) · [候选权重](../models/belief_counterfactual.pt)

## P2 规则、视觉与鼠标执行

| 独立验证 | 实测结果 |
| --- | --- |
| 首步邻域安全，随机与近角三格，共用 1,024 个种子 | 527 对 538 胜，+1.07 个百分点，p = 0.559。首点不同可产生不同雷图。 |
| 首步仅本格安全，随机与角格，共用另外 1,024 个种子 | 401 对 387 胜，−1.37 个百分点，p = 0.448。此批数据未复现蓝图声称的 +5 至 +7 个百分点。 |
| 四邻域 256 张初级盘 | 251 胜、5 次猜雷、零逻辑损失、零停滞。精确残局复核触发 8 次。 |
| Caldera 原生控件遮挡的 24 张截图 | 24 张均能给出确定步。2,880 格中确认 2,672 格（92.78%）。240 个可操作确定格用无遮挡线索重新证明，误读和错误证明均为 0。 |
| 隐去控件的同批 24 张截图 | 24 张整盘完全正确。 |
| 非整数格距的 125% 和 150% 两组重采样 | 48 张均可读取部分或全盘，28 张整盘一致，5,602 个已确认格全部正确。FFT 加空间格线复核独立恢复了 34 张的行列数，另外 14 张弃权。 |
| 陌生皮肤的实际浏览器右键 | 从屏幕数字证明目标有雷，独立读出剩余雷数减一，连续两帧确认，再注册会话模板。4 局共 8 次，两种格子底色均通过。 |

开局可按游戏公开声明识别，也可在界面选择。无猜模式仅在声明的生成规则下使用从已知首点击发的逻辑可解性先验，不能证明下一步时暂停。遮挡模式将缺失格保留为潜在雷位，对全部可行余雷数取确定结论的交集，只操作读取为未开的可见格。人类已有旗子在求解前回到未知状态。双键规划能合并多个数字所需的同一面旗，独立点击用最近邻及小批次 2-opt 排序。[规则实现](../ms/rule_prior.py) · [手势规划](../ms/chording.py) · [开局结果](deep_practical_openings.json) · [邻域与缩放](deep_variants.json)

另用 8 局全新 Caldera 盘做连续读屏回放，让游戏引擎实际执行从画面证明的动作。6 局推进到需要暂停，2 局在初始画面拒读，共执行 176 次开格、107 次插旗，零踩雷。截图的 92.78% 表示可读取格的比例。连续对局的结果不支持把这个比例解释成清盘率。[连续执行记录](deep_caldera_play.json)

色度网络使用归一化的有符号 RGB 前景差，训练 15,816 个样本，其中 1,416 个来自训练用浏览器棋盘。独立渲染的 3,600 个符号中，最高分分类有 3,593 个正确，超过色度置信度门槛的 3,217 个全部正确。在 212 张独立游戏与小棋盘截图中，开启色度辅助的整盘及部分读盘数与灰度一致，已读格均正确。色度辅助由用户选择。中途接管时，仅在独立剩余雷数、重复图案和公开线索排除其余可行解释后自动识别旗子。[色度训练](chroma_training.json) · [逐组读盘](deep_vision_validation.json) · [实际右键](deep_live_flags.json)

## P3 原生内核

Rust/PyO3 扩展包含原始约束、连通分量、有理消元的整数实现、任意精度轮廓 DP、按票号抽样、洪水展开、观测分组和有预算的残局树。置换表保留完整布局集合。可选 Zobrist 索引在散列命中后校验完整键，专门的碰撞测试把不同布局集合强制压到同一桶。跨回合的最优续步可以直接复用。Python 参考实现可用 `MINESWIFT_PYTHON_ONLY=1` 单独运行。[原生实现](../native/src/lib.rs) · [计时方法与逐项结果](deep_native_benchmark.json)

在本机相同输入的五次中位数测量中，包含转换成本的轮廓计数、64 个票号反解、洪水观测和 495 布局建树加搜索均得到一致结果。12,376 与 43,758 布局的端到端项目计时包含枚举、建树和搜索。在 250,000 工作单位下两例均未完成全部动作比较，超过 50 ms。工作预算耗尽时回到已验证动作或原策略。30–100 倍和 50 ms 大残局属于蓝图的性能目标，本轮测量尚未达到。[原生基准](deep_native_benchmark.json)

| 操作 | 本机实测 |
| --- | ---: |
| 轮廓计数 | 2.35 倍 |
| 编译轮廓并反解 64 个票号 | 1.95 倍 |
| 构建洪水观测 | 5.76 倍 |
| 495 布局建树并比较动作 | 2.50 倍 |
| 12,376 布局端到端 | 139.1 ms |
| 43,758 布局端到端 | 600.4 ms |

默认原生置换表与可选 Zobrist 表在 495 布局建树加搜索中分别耗时 8.32 ms 和 8.13 ms。在最终集之外的 256 张专家盘上，重新对照冻结候选、交付代码及 Zobrist 选项。53,652 个动作的公开盘面、动作类型、目标、雷率和最终结果逐一相同。[行动级一致性](deep_frozen_equivalence.json)

## 复现与交付

归档环境为 Windows x64、Python 3.14.4、CPU。先按首页创建 `.venv` 并安装依赖，以下 PowerShell 命令都在仓库根目录执行。本次使用的数值库版本记录在约束文件中。[安装步骤](../README.md#使用-mineswift) · [评测依赖](../requirements-eval.txt)

### 重放配对专家盘

从包含基线提交的 Git 检出导出旧策略和旧权重。评测器会在独立模块中加载旧策略，核对基线权重的 SHA-256，再用当前求解器和已随仓库提供的候选权重跑另一方。

```powershell
$py = '.\.venv\Scripts\python.exe'
$base = '.nexa/replay/baseline-62652b2'
$snapshot = '.nexa/replay/baseline-62652b2.zip'
New-Item -ItemType Directory -Force .nexa/replay | Out-Null
git archive --format=zip --output=$snapshot 62652b2950563ffc431e1106284bc8fa044530e1 ms models/belief_rl.pt
if ($LASTEXITCODE -ne 0) { throw '导出基线失败，请确认本地 Git 历史包含该提交。' }
Expand-Archive -LiteralPath $snapshot -DestinationPath $base -Force
& $py -m experiments.counterfactual eval --baseline $base --model models/belief_counterfactual.pt --seed 5810000 --games 4 --jobs 1 --out reports/local/deep-smoke.json
```

这四盘复用开发集的前四个种子，可对照开发档案的 `boards` 数组。完整重放可在同一个 PowerShell 窗口运行下面两条命令。最终集已用于这次验收，后续调参须另选种子。[开发档案](deep_dev_5810000.json) · [最终档案](deep_test_5900000.json)

```powershell
& $py -m experiments.counterfactual eval --baseline $base --model models/belief_counterfactual.pt --seed 5810000 --games 4096 --jobs 8 --out reports/local/deep-dev.json
& $py -m experiments.counterfactual eval --baseline $base --model models/belief_counterfactual.pt --seed 5900000 --games 16384 --jobs 8 --out reports/local/deep-final.json
```

### 从归档标签重训

第二代以第一代权重初始化，并读入两轮标签。重训文件单独写在 `.nexa/replay/`。同环境复核最终文件时，保持输出文件名 `belief_counterfactual.pt`，其归档 SHA-256 为 `22ba3cee481738adb14b5f78818b57e881ffaba6726653879607734c4c8d0bb0`。[两轮标签](../data/counterfactual_training.zip) · [训练指标](../models/belief_counterfactual.json)

```powershell
$py = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force .nexa/replay | Out-Null
& $py -m zipfile -e data/counterfactual_training.zip .nexa/replay
& $py -m experiments.counterfactual train --seed 5100000 --data .nexa/replay/cf-round1 --epochs 12 --out .nexa/replay/cf-generation1.pt
& $py -m experiments.counterfactual train --seed 5100001 --data .nexa/replay/cf-round1 .nexa/replay/cf-round2 --epochs 12 --init .nexa/replay/cf-generation1.pt --out .nexa/replay/belief_counterfactual.pt
Get-FileHash .nexa/replay/belief_counterfactual.pt -Algorithm SHA256
```

### 求解回归

安装原生扩展后，本次验收记录了 526 项 Python 测试通过。强制 Python 参考后端的求解、残局与后验专项 257 项通过，Rust 的强制哈希碰撞测试通过。发布验证还核对三份历史统计档案及 11 个历史残局。发布权重 `belief_rl.pt` 的 SHA-256 为 `505985d5d667df43bc9cd0a6de5475d9fe6108f600167ee30b1a3560a80adcca`。[发布校验](../experiments/verify_release.py)

```powershell
.\.venv\Scripts\python.exe -m pip install ./native
$env:PYO3_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
cargo test --locked --manifest-path native/Cargo.toml
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.verify_release
```

### Windows 便携包自检

按首页命令构建后，压缩包及其校验文件位于 `release/deep-upgrade/`。构建器从同一份源码快照编译 Rust 扩展，对编译诊断路径做映射，核对打入便携包的扩展哈希，然后在暂存目录和最终目录分别运行 EXE 自检。下面的 PowerShell 示例会校验 ZIP，解压到一个新的临时目录，并等待**解压出来的 EXE** 写出自检 JSON。这样可以检查发行包是否含有同一版本的 `ms.native` 与残局模块。[构建命令](../README.md#构建-windows-便携包) · [构建器](../packaging/build_windows.py) · [构建时自检记录](deep_packaged_smoke.json)

```powershell
$zip = 'release/deep-upgrade/Mineswift-Windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP 校验失败' }
$unpacked = Join-Path $env:TEMP ('Mineswift-' + [guid]::NewGuid())
Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
$exe = Join-Path $unpacked 'Mineswift\Mineswift.exe'
$report = Join-Path $unpacked 'self-test.json'
$process = Start-Process -FilePath $exe -ArgumentList ('--self-test "{0}"' -f $report) -WindowStyle Hidden -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "EXE 自检失败，详见 $report" }
Get-Content -LiteralPath $report -Raw
```

v0.3.0 交付 ZIP 为 280,535,584 字节，SHA-256 为 `4e97ea636e37016067fcfe2ad095068e16bd58765212ce644a0e55ff0089c70d`。压缩包包含锁文件中 26 个 Rust 依赖的许可。解压后 EXE 与构建目录的 EXE 哈希相同。自检返回版本 `0.3.0`，加载三种策略，执行一次蒸馏打分，核对灰度和色度通道、原生残局与 Zobrist 表，并实际创建桌面窗口。[解压运行记录](deep_archive_smoke.json) · [发行附件](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.0)

v0.3.1 的解压自检还核对实际桌面窗口提交的策略 `distilled`、无参数策略选择加载的 `belief_counterfactual.pt` 权重哈希，以及默认策略在测试盘上执行的条件比较次数。[v0.3.1 解压自检](v0.3.1_windows_smoke.json) · [发行附件](https://github.com/MLGBJDLW/Mineswift/releases/tag/v0.3.1)
