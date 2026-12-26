# Stage 1 交互升级与专家盘验证

在本机 Chrome 中运行同一批 24 张 16×30、99 雷专家盘，平均每局从 **9.00 秒降到 3.17 秒**，总耗时缩短 **64.8%**。两版逐盘胜负及猜格次数一致，共猜 57 次，确定步误开雷格和错误插旗均为 0。[下一阶段路线图](next_stage_roadmap.md) · [逐盘记录](stage1_interaction.json)

## 实玩入口的变化

- 同一轮推理证明多个格子安全时，先整盘核对一次，再用 `plan_actions` 规划双键和逐格打开。每个手势前检查已知线索、目标格及遮挡。双键还检查数字周围的实体旗和邻格。连锁展开改变了目标时跳过该手势。批次结束后须读到连续两帧一致、已发送的目标全部展开、旧线索和余雷数相符，才会继续。猜格、旧旗处理和补旗单独确认。混合模式用实测的补旗确认时间和批内左击时间估算是否值得补旗。[实玩循环](../ms/play_web.py) · [手势规划](../ms/chording.py)
- 桌面捕获在同一绑定会话中复用 MSS 句柄。专家盘原有的 485 个逐点窗口归属查询改为四角检查与上层可见窗口矩形相交检查，按键前仍检查实际落点。批内若鼠标被移走、用户按下鼠标或 Esc，会交还控制。最近 16 次确认读回的响应时间用于调整轮询频率、双帧间隔和普通左键按压时长。[桌面输入](../ms/desktop_grid.py) · [区域捕获](../ms/screen_capture.py) · [稳定读回](../ms/web_chrome.py)
- 在桌面界面粘贴网址后，助手优先绑定该标签中受支持的 DOM 或经典 Canvas。网页适配器无法读盘时进入原有截图校准流程。遇到多个候选棋盘或所选盘型与网页矛盾时，提示重新选择。[桌面会话](../ms/app_session.py) · [浏览器适配器](../ms/web_browser.py)

## 配对结果

| 用途与半开种子区间 | 盘数 | v0.3.1 总耗时 | 本次总耗时 | 耗时缩短 | 整盘校验次数（旧 → 新） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发复测 `[6600100, 6600112)` | 12 | 93.682 秒 | 41.642 秒 | 55.6% | 5,298 → 1,749 |
| 验证 `[6600200, 6600212)` | 12 | 122.303 秒 | 34.334 秒 | 71.9% | 5,010 → 1,647 |
| 合计 | 24 | 215.985 秒 | 75.976 秒 | **64.8%** | **10,308 → 3,396** |

24 盘实际发送的手势由 3,436 次增至 4,073 次。混合模式在批内左击便宜时会多用左键，减少需要独立读回的补旗。升级后共执行 792 个批次，跳过 288 个局部画面已变化的计划手势。整盘校验次数减少 67.1%。

验证组有 11 盘耗时缩短至少 60%。种子 `6600206` 只走了 4 个手势就在猜格时结束，两版都没有形成批次。开发组的整体降幅低于路线图目标。以上时间覆盖本地浏览器 DOM 通道，Windows 原生游戏的整局耗时和 Esc 交还延迟仍待实机测量。

## 验证方法

基线使用提交 `663085e` 的实玩代码和权重。两个版本各自在无头 Chrome 158.0.8127.89 中对每张棋盘从头玩到终局。测试页接收真实浏览器鼠标事件，由独立的 `Minefield` 处理布雷、插旗、连开和胜负，向页面返回可见格子的变化。两版使用相同种子、近角首步开空、默认蒸馏策略、混合手势和自适应成本开关。计时从首次决策开始，到终局读回完成。浏览器启动、首次绑定和模型加载在计时前完成。[计时脚本](../experiments/interaction_benchmark.py)

共 **537 项 pytest 测试通过**。新增回归覆盖错误实体旗、批内连开、部分目标延迟更新、计数器异常、窗口遮挡、鼠标接管、MSS 句柄释放、网址回退和滚动页面上的 Canvas 局部读回。Windows 源码入口自检通过，默认策略复现了 11 个归档残局和 64 张归档专家盘的结果。[发布回归](../experiments/verify_release.py)

在仓库根目录用安装了网页依赖的 Python 运行。下面的 PowerShell 命令在临时目录展开基线源码与权重，两份计时输出写入 `reports/local/`。

```powershell
$ref = Join-Path $env:TEMP ("mineswift-663085e-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $ref | Out-Null
$zip = Join-Path $ref "reference.zip"
git archive --format=zip -o $zip 663085e ms models
Expand-Archive -LiteralPath $zip -DestinationPath $ref
$py = ".\.venv\Scripts\python.exe"
& $py experiments/interaction_benchmark.py --player-root $ref --seed 6600200 --games 12 --out reports/local/stage1-baseline.json
& $py experiments/interaction_benchmark.py --seed 6600200 --games 12 --out reports/local/stage1-upgraded.json
& $py -m pytest -q
```
