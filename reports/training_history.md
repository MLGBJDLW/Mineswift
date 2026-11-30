# 经典策略的训练与历次专家盘评测

原版 RolloutActor 和小残局复核 VerifiedActor 的训练曲线、基线与开局对照保存在这里。各节沿用各自实验的盘型、种子和对手。命令从仓库根目录在项目 Python 环境中运行。深度升级的蒸馏候选另用 16,384 张专家盘验收。[当前结果与复现](deep_upgrade_validation.md) · [返回项目首页](../README.md)

## 原版策略的三批专家盘

原版策略为使用小规模推演的 RolloutActor，冻结权重 SHA-256 为 `505985d5d667df43bc9cd0a6de5475d9fe6108f600167ee30b1a3560a80adcca`。16×30、99 雷，在 480 格中均匀随机选首点，再在首点及相邻格以外均匀布雷。每个种子固定雷图和首点，模型与 endgame 各玩一次。全程只给模型可见的棋盘，整局胜负计分。几何、网站和桌面测试单独统计。

| 独立种子区间（含两端） | 原版模型与小规模推演 | endgame |
|---|---:|---:|
| [530000–531023](belief_rl_holdout_1024.json) | 540 / 1024 | 521 / 1024 |
| [650000–651023](web_guess_holdout_1024.json) | 532 / 1024 | 516 / 1024 |
| [830000–831023](release_eval_830000.json) | 539 / 1024 | 520 / 1024 |
| 合计 | **1611 / 3072（52.44%）** | **1557 / 3072（50.68%）** |

原版策略的 95% Wilson 区间为 50.67%–54.20%。同盘差值为 +1.76 个百分点，配对 bootstrap 的 95% 区间为 +0.26 至 +3.26 个百分点。前两批成绩在运行第三批前已经公开用于本项目比较，合计是历史汇总。第三批单独的配对检验 p=0.200。

在 Windows 的 CPU 环境、Python 3.14.4 下复现。以下命令从仓库根目录执行，复跑输出写入独立文件。

```console
python -m pip install -r requirements-web.txt -c requirements-eval.txt
python -m experiments.verify_release
python -m experiments.release_eval --games 1024 --seed-base 830000 --jobs 8 --out replay.json
```

`verify_release` 从三个报告逐盘核对模型文件、种子、首点与胜局数，还通过桌面默认入口重放 11 个已知残局，逐一核对落点、踩雷概率、相容雷图数与终局可赢数。`release_eval` 固定使用原版策略复现上表。GitHub Actions 会运行测试、执行上述核验，并抽取四盘重放原版策略。

## 训练曲线与独立验证胜率

针对必须猜的局面，项目还做了两组等预算续训，比较共享一雷时的风险差异，以及安全概率相同时点开不同格子的信息价值。1,024 张独立专家盘上，当时的桌面策略赢 524 盘，普通续训赢 537 盘，专项续训赢 538 盘。专项组的猜格存活率为 81.55%，普通续训为 81.54%，差异不足以更换发布权重。[概率例子、猜格指标和训练对照](guess_patterns.md)

小残局复核已经接入经典八邻域玩法。它按模型评分检查候选格，只有能证明其他落点在最优后续走法下能赢更多雷图时才换格。两批共 4,096 张新专家盘上，复核策略比原版多赢 20 盘，整盘胜率由 51.78% 升到 52.27%，猜格存活率由 81.67% 变为 81.74%。[残局实例、两批同盘评测与复现命令](guess_patterns.md#对模型的猜格做残局复核)

后续针对小残局复核的历史四批共 **16,384 张独立专家盘**，小残局复核赢 **8,442 盘（51.53%）**，原版赢 8,348 盘（50.95%），endgame 赢 8,435 盘（51.48%）。复核版比原版多赢 94 盘，配对胜率差为 +0.57 个百分点，95% 区间为 +0.39 至 +0.76 个百分点。另测了 17,392 条终局分支训练出的中盘模型、更大范围的搜索，以及条件二选一策略。三者均未显示出超越小残局复核的独立增益。[训练信号、四批逐盘对照与复现命令](terminal_returns.md)

![原版训练、两次续训与当时各自的独立验证胜率](training_progress.png)

图中从左到右是整盘模型的初次训练和两次续训。两次续训都从同一份发布权重出发，横轴各自从零计数。上文的中盘分支实验单独拟合七个系数，结果见对应的逐盘对照。

- **上排看训练时赢了多少。** 每批用 16 张新雷图，每张采样 4 盘。细线是该批 64 盘的胜率，粗线是最近 8 批的平均值。
- **中排看模型怎么学。** 最早那次训练缺少损失记录，所以左图画的是梯度范数，表示这一批给模型的更新信号有多强。中、右两图是每批最后一次更新的策略损失（loss）。每批换一组雷图和猜格轨迹，损失会随样本波动，也可以为负。只凭这条线无法判断模型是否更会赢。
- **下排看续训后有没有变强。** 所有策略用实际部署时的选格方式，挑战同一组未参与训练的专家盘，每盘首点也相同。比较这些横条，就能看到换权重后多赢或少赢了多少盘。

这次从原版模型追加 **3,072 张新专家雷图，共 12,288 盘**。训练最初和最后各 32 批的胜率分别为 41.50% 和 50.59%。另取 1,024 张相同雷图、相同随机首点作验证，原版赢 550 盘，endgame 赢 544 盘。追加 2,048、6,144、12,288 盘的候选分别赢 542、543、542 盘。最佳候选相对原版少赢 7 盘，差值的配对 95% 区间为 −2.73 至 +1.27 个百分点。继续发布原权重，保留另一组最终测试种子供后续实验。[实验方案、每批指标与逐盘结果](belief_selection_1100000.json)

使用 `python -m pip install matplotlib` 安装绘图依赖后，运行 `python -m experiments.plot_training` 可以重新生成图片。复现实验时给报告另取文件名。

```console
python -m experiments.belief_selection --train-start 1100000 --validation-start 1130000 --test-start 1150000 --checkpoints 512 1536 3072 --validation-games 1024 --validation-endgame --jobs 10 --out replay_training.json
```

在 1,024 张新的随机首点专家盘上，当时的原版模型赢 532 盘，扩大候选搜索赢 536 盘，endgame 赢 516 盘。当时的原版模型的 492 次失败全部来自猜测。在可精确求解的 267 个失败前局面中，11 个落点有更高终局胜率的替代格。113 个致命落点存在可互换的安全格，即使知道两格以外所有安全格的数字也无法区分两种布局。这些统计可以重叠。[残局复盘与逐盘结果](web_guess_holdout_1024.json)

续训使用独立布雷种子，仍然只给终局胜负奖励。先导实验追加 1,024 条轨迹，同盘评测为 248 胜和 251 胜。随后预先固定三段互斥的种子，追加 4,096 条轨迹，仅在 512 张验证盘上筛选三个检查点。同一训练棋盘的四条轨迹始终属于同一组。三个候选分别赢 266、270、272 盘，原权重赢 271 盘，均未通过预设门槛，最终测试集仍封存。优化日志按 epoch 保存代理目标损失、梯度范数、近似 KL 和裁剪比例。[先导实验](belief_continuation_probe.json) · [预设规则与筛选结果](belief_selection_710000.json)

## 从零训练与历次评测

### 终局奖励与过拟合控制

第一版整盘网络用卷积与全盘池化对各格打分，训练时只在合法格中采样。每次猜测共用本局的终局回报，胜为 +1，负为 −1。完全靠推理获胜的盘计入样本，但不给猜格策略产生梯度。留出评测固定权重，选得分最高的合法格。24 盘链路测试采到 51 次猜测，进行了 3 次参数更新，参数变化的 L2 范数为 0.391。随后用新的随机权重训练 512 盘，共 1,100 次猜测、32 次更新。[链路测试](rl_smoke_24.json) · [训练记录](rl_train_expert_512.json)

独立的 256 张专家盘上，首版模型赢 92 盘，`endgame` 赢 133 盘，单方获胜盘数为 25 对 66。配对差为 −16.02 个百分点，95% 区间为 −23.05 至 −8.98 个百分点。双方均未出现确定步失败或中途停机。[逐盘结果](rl_vs_endgame_expert_256.json)

```console
python -m ms.rl train --games 24 --seed-base 460000 --model-seed 13 --batch 8 --checkpoint reports/local/history/models/rl_smoke.pt --out reports/local/history/rl_smoke_24.json
python -m ms.rl train --games 512 --seed-base 470000 --model-seed 17 --batch 16 --checkpoint reports/local/history/models/rl_guess.pt --out reports/local/history/rl_train_expert_512.json
python -m ms.rl compare --checkpoint reports/local/history/models/rl_guess.pt --games 256 --seed-base 480000 --jobs 6 --out reports/local/history/rl_vs_endgame_expert_256.json
```

第二轮训练为同一雷图和首点采样四条独立动作轨迹，以各轨迹的终局回报减去另外三条的平均回报计算优势，每批做三次裁剪更新。整组全胜或全负也计入训练预算。三个模型各用了 2,048 张雷图、8,192 条轨迹。[训练依据与方案](rl_methods_research.md)

- 原始棋盘模型读取可见格和雷数。带雷率输入的模型还读取各格精确雷率。相容布局不超过 96 种且未开格不超过 48 个时，还可以计算开格后的信息量、辨识布局的机会和预计开空范围。
- 动作价值模型将获胜概率拆为本步存活概率与存活后最终获胜的概率。后一项初值为 0.5，训练标签来自真实轨迹的终局胜负。
- 原版经典策略在相容布局有 3 至 32 种、未开格最多 24 个时，对模型排序最靠前的至多 8 个格子逐一推演到终局。该阶段的桌面策略在未开格最多 40 个、相容布局有 3 至 512 种时还会做终局复核，窗口会显示所选格在最优后续走法下能赢多少种布局。

192 盘开发集上，带终局推演的雷率模型赢 102 盘，直接选格赢 100 盘，`endgame` 赢 105 盘。按开发集结果选定模型后，首批 1,024 张留出盘上分别赢 540、539、521 盘。原始输入对照赢 455 盘，价值模型及其推演版本分别赢 507、513 盘，首版强化学习模型赢 371 盘。后续复验与合计结果见前文。[开发集对照](belief_value_rl_dev_192.json) · [留出集与权重校验值](belief_rl_holdout_1024.json)

```console
python -m experiments.belief_rl train --jobs 8 --checkpoint reports/local/history/models/belief_rl.pt --out reports/local/history/belief_rl_train_2048.json
python -m experiments.belief_rl train --raw-only --jobs 8 --checkpoint reports/local/history/models/raw_group_rl.pt --out reports/local/history/raw_group_rl_train_2048.json
python -m experiments.belief_rl train --value --lr 0.002 --jobs 10 --checkpoint reports/local/history/models/value_rl.pt --out reports/local/history/value_rl_train_2048.json
python -m experiments.belief_rl compare --jobs 12 --games 1024 --seed-base 530000 --checkpoint reports/local/history/models/belief_rl.pt --raw-checkpoint reports/local/history/models/raw_group_rl.pt --value-checkpoint reports/local/history/models/value_rl.pt --rollout --out reports/local/history/belief_rl_holdout_1024.json
python -m experiments.belief_audit --checkpoint reports/local/history/models/belief_rl.pt --out reports/local/history/belief_rl_dev_first_guess_512.json
```

上述重训命令将权重和报告写入 `reports/local/history/`。其他复跑也可以给 `--checkpoint` 和 `--out` 另取文件名，以保留本机的发布权重。

### 首点和精确概率基线

`ms.eval` 默认在全盘均匀随机选首点。`interior` 只选内部，`edge` 只选边缘，`near-corner` 和 `near-corner-3` 从四个对称近角位置选取，`center` 固定居中。首点改变会改变允许布雷的位置。比较首点规则时共享种子；比较策略时同时固定种子、首点和雷图。

每种首点规则 1,200 局，`endgame` 的结果分别为随机 52.00%、内部 54.00%、近角 52.42%、边缘 53.75%、居中 54.92%。新一批 2,000 局中，随机赢 1,061 局，`near-corner-3` 赢 1,069 局。这些试验尚不足以确定更好的固定开局。[首点评测](expert_opening_sweep_1200.json) · [独立复验](expert_opening_replication_2000.json)

```console
python -m ms.eval --preset expert --policy endgame --opening random
python -m ms.eval --preset expert --games 1200 --seed-base 400000 --jobs 12 --policy endgame --compare-openings random,near-corner,interior,center,edge
python -m ms.eval --preset expert --games 2000 --seed-base 410000 --jobs 12 --policy endgame --compare-openings random,near-corner-3
```

固定居中首点的历史基线中，`exact` 在 2,000 局专家盘胜率为 50.75%（95% 区间 48.6% 至 52.9%），985 局输在猜测。1,000 局复验为 51.1%，两批均未记录确定步失败。另一次 400 局同盘比较中，`exact` 赢 209 盘，局部启发式 `min_prob` 为 0 胜。256 盘需要猜测；590 个猜测局面中，最安全候选的含雷概率中位数为 16.6%，范围为 0.3% 至 50%。单步雷率不能直接换算成整局胜率。[基线报告](expert_2000.json) · [复验](expert_1000_final.json)

### 前瞻和残局树

| 实验 | 同盘结果 | 解释 |
|---|---|---|
| [一步前瞻，1,000 盘](lookahead_vs_exact_expert_1000.json) | `exact` 505 胜，`lookahead` 509 胜 | 最低雷率并列时比较下一步能否证出安全格。差值 +0.4 个百分点，95% 区间 −1.2 至 +2.0 |
| [有界精确残局，首批](endgame_vs_exact_expert_1000.json)及[复验](endgame_vs_exact_expert_replication_1000.json) | 两批各 1,000 盘，`exact` 合计 50.60%，`endgame` 合计 52.55% | 在至多 160 种布局和 48 个未开格时，按点击后能观察到的数字与开空范围分支，合计差值 +1.95 个百分点 |
| [两步存活，1,000 盘](midgame_vs_endgame_expert_1000.json) | 基线 49.70%，`midgame` 50.10% | 评估至多 8 个雷率相近的候选，区间包含零 |
| [扩大搜索树，1,400 盘](deep_endgame_vs_endgame_expert_1400.json) | 基线 52.50%，`deep_endgame` 52.57% | 搜索上限提高到 1,000 种布局和 64 个格子，收益尚不明确 |
| [随机首点推演试验](expert_random_rollout_192.json)及[512 盘复验](expert_random_rollout_holdout_512.json) | 试验双方均 103/192；复验为 275 对 276 | 三个候选共享至多 12 个假想布局 |
| [不可区分的二选一，1,000 盘](expert_random_deadguess_1000.json) | 基线 518 胜，`deadguess` 516 胜 | 能证明两格互换不会改变外围线索时优先猜，未改善总体成绩 |

另有 1,000 局残局复盘，`endgame` 为 541 胜、459 负。失败中 255 次落在已经求出最优动作的有界残局，196 次超出树的范围，7 次在范围内未完成求解，1 次使用了采样概率。赛后在 123 个失败局面找到不可区分的雷格与安全格互换。这描述的是当时的局面，不能推断本局所有早期走法都会失败。[失败复盘](endgame_loss_audit_1000.json)

```console
python -m ms.eval --preset expert --games 1000 --seed-base 100000 --jobs 12 --opening center --compare exact,lookahead
```

```console
python -m ms.eval --preset expert --games 1000 --seed-base 200000 --jobs 12 --opening center --compare exact,endgame
python -m ms.eval --preset expert --games 1000 --seed-base 201000 --jobs 12 --opening center --compare exact,endgame
```

```console
python -m ms.eval --preset expert --games 1000 --seed-base 300000 --jobs 12 --opening center --compare endgame,midgame
python -m ms.eval --preset expert --games 1400 --seed-base 310000 --jobs 12 --opening center --compare endgame,deep_endgame
python -m experiments.loss_audit --games 1000 --seed-base 320000 --jobs 12 --out reports/loss_audit_replay.json
```

```console
python -m ms.eval --preset expert --opening random --games 512 --seed-base 440000 --jobs 12 --compare endgame,rollout
python -m ms.eval --preset expert --opening random --games 1000 --seed-base 450000 --jobs 12 --compare endgame,deadguess
```

该实验参考 David Hill 对小残局进行完整分支分析的做法，仍由冻结模型提出候选，在至多 48 种布局、28 个未开格时，用有界精确搜索评价候选的终局胜数。512 张新的随机首点专家盘上，当时的基线策略赢 **266** 盘，实验策略赢 **267** 盘。只有五张盘胜负不同，实验策略独赢 3 盘、当时的基线策略独赢 2 盘，差值的 95% 配对区间为 −0.59 至 +0.98 个百分点。发布版继续使用当前猜格策略。[逐盘报告](actor_tree_925000.json) · [作者的搜索方法](https://github.com/DavidNHill/JSMinesweeper#brute-force-analysis)

```console
python -m experiments.actor_endgame_probe --games 512 --seed-base 925000 --jobs 6 --out tree-replay.json
```

### 早期监督学习对照

历史实验曾用 13×13 的局部窗口预测雷率。3,000 盘产生 8,118 个真实猜测局面，网络有 18,945 个参数，验证集平均绝对误差为 0.058，准确率为 89.5%。400 局实战中，`learned` 只重排猜格，胜率为 41.0%，同盘 `exact` 为 52.3%。这套数据和模型用于历史对照，该阶段的发布权重从随机初始化开始，只按终局胜负优化。[同盘报告](learned_vs_exact_400.json)
