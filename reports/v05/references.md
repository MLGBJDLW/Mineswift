# 专家盘的对照程序

这次比较使用同一雷图、同一首点和同一终局判定。每个程序只能根据可见格和总雷数作决定。不同程序消耗的时间并不相同，本实验衡量实际获胜率，没有对每步耗时强行拉齐。各项目自述的胜率可能有完全不同的首点保护、布雷机制和样本量，因此不与这里的实测结果混排。

## Java 求解器

使用 [David Hill 的 Minesweeper](https://github.com/DavidNHill/Minesweeper/tree/b8454bff02857c9a97541479bd4660f16d295920) 同一提交中的三种设置。每个实例只使用一个求解线程，多盘之间并行。驱动将雷图交给游戏环境，统一下第一步，然后逐次执行原求解器返回的开格动作。设置采用 `NO_FLAG`。每一局的实际开格序列都交给独立的 Python 环境重新执行。[原设置定义](https://github.com/DavidNHill/Minesweeper/blob/b8454bff02857c9a97541479bd4660f16d295920/MineSweeperSolver/src/minesweeper/solver/settings/SettingsFactory.java) · [本地适配器](../../experiments/arena/HillReplay.java)

| 记录中的名称 | 上游配置 | 基本布局上限 | 搜索节点上限 |
| --- | --- | ---: | ---: |
| `hill` | `SMALL_ANALYSIS` | 400 | 300,000 |
| `large`、`deep_replication` | `LARGE_ANALYSIS` | 4,000 | 20,000,000 |
| `extra_depth` | `VERY_LARGE_ANALYSIS` | 20,000 | 200,000,000 |

布局上限与其他参数共同起作用。更大的上限未必能提高同一批棋盘的胜率。三档属于同一个程序，不能当成三个独立团队。独立复测子集与首次深搜比较不重叠，额外深度的少量棋盘是复测子集的一部分。[分组方案](protocol.md) · [运行原始对照](../../experiments/arena/hill.py) · [另批深搜复测](../../experiments/arena/replicate.py)

## 其他公开决策程序

| 程序 | 本轮输入与设置 | 重要差异 |
| --- | --- | --- |
| [wangyuanchuan2022 / minesweeper_help](https://github.com/wangyuanchuan2022/minesweeper_help/tree/676223e8d4b1f41f00c8b9ac32b061e83f65919e) | 逐步调用 C++ `decide`，自动配置返回 `dstar=256`。边界补零，坐标换算为从 1 开始的列和行 | 资源耗尽的局保留为未完成，保守比较一律给对方计胜。加大预算重试另报。[原始调用](../../experiments/arena/pseq.py) · [限制](../../experiments/arena/bounded_pseq.py) · [重试](../../experiments/arena/recheck.py) |
| [Ed Logg / MineSweeper](https://github.com/EdLogg/MineSweeper/tree/2e8868d737bf4e5de79ea9b711a30a51d9debe64) | v1.2g 的默认 1,000 解配置，临时编译副本记录实际有效的开格 | 为 GCC 调整局部变量作用域，在四处关联查询前检查是否有有效的边界索引。这里的成绩属于这个适配版本。[适配改动](../../experiments/arena/logg.py) |
| [gamescomputersplay / minesweeper-solver](https://github.com/gamescomputersplay/minesweeper-solver/tree/41c99aefb17ea20a3d483de47e9cd718f7cc77a7) | 完整求解，不启用快速简化，平局选择使用独立随机流 | 用组合遍历去除同一集合的重复排列。比较了所有 0 至 8 个格子的子集顺序，并在两种开局各 128 盘的预检上核对新旧点击轨迹。[适配器](../../experiments/arena/groups.py) |
| [ztxz16 / Mine](https://github.com/ztxz16/Mine/tree/ae11d8f29c32c967e321f5585bd9923450dc8f99) | 使用原始头文件的默认参数，按顺序执行 `GetCLKPoints` 的所有选点 | 公开首点所在象限翻至左上，执行前反向映射。跳过同批已展开格。[C++ 接口](../../experiments/arena/numeric_mine.cpp) |
| [mrybok / SlopSweeper](https://github.com/mrybok/SlopSweeper/tree/0bb1536ec23844621b268d4e513bce7e9d02615831a5dfb5a1e8a6c267a72ac0) | 在给定首点后按原始 `solve` 的结果开格，需猜时调用 `trade-corner` 及其残局搜索 | Node 直接载入上游 TypeScript 算法，使用原有平局生成器，独立种子。各方统一采用本次评测首点。[TypeScript 调用](../../experiments/arena/public_trade.mjs) |

## 公开神经网络

分别读取 [esuldin 的 CNN 专家盘权重](https://github.com/esuldin/minesweeper-ai-solver/tree/76d4a494278334b332d5e5f4c0b044b41b9d106b) 与 [AlexMGitHub 的双重深度 Q 网络权重](https://github.com/AlexMGitHub/Minesweeper-DDQN/tree/df9c2f892e32727c63b026cd195ccb2efaae1ff1)。按各自的输入编码和选格规则做批量前向推理。独立数值实现核对输出后，重新验证实际点击序列。模型文件、提交号、参数摘要和适配器摘要记在对照清单中。[权重读取、推理和验证](../../experiments/arena/neural.py)

这些外部程序和网络仅用于对照。Mineswift 的续局标签通过自身模拟相容布局生成，Windows 包不包含外部参赛模型或外部求解器。

## 旧版与解释边界

`distilled` 指升级前代码和权重的固定快照，`candidate` 指第一版分轮推演模型，`champion` 是加入三项复核的内部文件夹名。最后这个名字只标识程序版本。排名结论需要看逐盘结果、置信区间和多重比较校正。即便某一批实验显著领先，也无法据此证明超过从未在同一条件下测试的程序、其他搜索预算或所有未来版本。
