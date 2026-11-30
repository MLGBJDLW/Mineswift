# 视觉训练与整盘读屏验证

下面记录灰度识别器从彩色字形训练到圆角格面标定的三轮实验。表中的「整盘全对」要求每一格均读出且正确。后来的局部遮挡模式另外统计已确认格与可证明的操作。命令从仓库根目录在项目 Python 环境中运行。[遮挡、缩放与实际操作验收](deep_upgrade_validation.md#p2-规则视觉与鼠标执行) · [返回项目首页](../README.md)

## 图块识别与截图回归

窗口截图先用 OpenCV 定位格子。两种颜色的亮度接近时，定位器还会按 RGB 色块寻找格线。格子内部按其底色提取笔画，卷积分类器 `models/tile_vision.pt` 批量识别数字 1 至 8、旗和雷。相同颜色的空白格还要结合本盘数字的底色区分已开和未开。分类分数低于 0.995 或底色归属不清时，程序暂停读盘，允许提供样本。

曾有四张实盘都停在青色方块字 6。旧模型在 5 和 6 之间摇摆，给 6 的分数为 0.514 至 0.978。另一次蓝底盘停在双色旗，灰青盘则把已开和未开格的共用底色当成了同一种状态。现在通过格子两侧的高光、阴影和内部颜色变化识别凸边，并在训练中独立改变符号、笔画颜色和背景。三种失败棋盘的截图裁片在三个缩放比例下逐格回归。[实盘回归](../tests/test_online_capture.py)

### 彩色图块训练基线

上一轮从原视觉权重续训 14 轮，使用 54,000 张合成彩色格、18,000 张字形掩模和 36,000 张 Chrome 原生渲染图块。浏览器样本用本机的 16 个字体家族、14 至 38 像素格宽、多种字重和偏移，也包含单双色旗与陌生符号。训练完成后将新旧权重按 80% 和 20% 插值。推理仍只运行一个 130,108 参数的卷积网络。这两个做法分别借鉴了随机改变训练画面和微调后进行权重插值的研究。[Domain Randomization](https://arxiv.org/abs/1703.06907) · [WiSE-FT](https://arxiv.org/abs/2109.01903)

| 验证项目 | 旧权重 | 本轮权重 |
|---|---:|---:|
| 6,000 个彩色数字、旗、雷，读对 / 错认 / 拒读 | 5,561 / 18 / 421 | 5,844 / 3 / 153 |
| 其中 600 个数字 6，读对 / 错认 / 拒读 | 593 / 0 / 7 | 596 / 0 / 4 |
| 另外 600 个陌生符号，被误认 | 7 | 5 |
| 四个最终留出字体、三种皮肤、三种格宽，整盘逐格正确 | 24 / 36 | 26 / 36 |

最终字体组单独保留至权重选定后评估。2,880 个浏览器数字中，新模型读对 2,820 个，拒读 60 个，错认 0 个。两版均读对这组的全部 360 个 6。仍有 10 张棋盘因个别字形拒读，其中六张的格宽为 16 像素。整盘测试从已知格线开始，包含截图解码和自动判别未开格。[分类与分色评测](tile_vision.json) · [按字体、配色和格宽拆分的结果](tile_skins.json)

### 小字号整盘截图训练

复查上轮拒读的 10 张棋盘，60 个拒读数字的第一候选全部正确，52 个来自 16 像素格。Tw Cen MT 的 7 占 28 个，次选都是陌生符号。Constantia 的 1、2、3 分别占 6、20、6 个。在 16 像素深色盘上，单独切换 Constantia 的 OpenType 等高数字，拒读从 12 减至 0。只把 Tw Cen MT 字号从 12.16 增至 15 像素，拒读从 8 减至 0。保留一像素裁边对原先拒读的 52 个小格都没有帮助。[逐格分数、笔画尺寸与控制实验](tile_small_diagnosis.json)

本轮用扫雷引擎生成 1,152 个可实际走到的半开局面，再由 Chrome 整盘截图。6 种训练皮肤覆盖 18 个字体家族，321 张截图的格宽为 16 像素。按线上读盘的裁切方式取得 45,716 个带标签的数字和旗子，并额外复习旧权重拿不准的 3,422 格。再混合 60,000 个独立生成的图块训练 12 轮，置信阈值为 0.995。原先失败的两种字体已纳入训练，原 36 张棋盘用于回归。另有四种新皮肤和四个新字体家族，在选定权重后才评估。[训练配置和分类型指标](tile_small_training.json)

| 同图对照，整盘逐格正确 | 训练前 | 训练后 |
|---|---:|---:|
| 原 36 张回归棋盘 | 26 / 36 | 36 / 36 |
| 新皮肤，已知格线 | 74 / 128 | 89 / 128 |
| 其中 16 像素格 | 19 / 32 | 23 / 32 |
| 新皮肤，给出棋盘矩形和行列、自动拟合格线 | 51 / 128 | 59 / 128 |
| 独立游戏 Caldera 四种原生主题，已知格线 | 0 / 24 | 0 / 24 |

新皮肤对照在 32 个布局上分别渲染 14、16、20、24 像素四档。已知格线时，18 张由拒读变为全对，3 张由全对变为拒读。两版均未输出错误整盘。Caldera 使用独立游戏自己的引擎和渲染器，四种主题各测两个局面和三个格宽。24 张都停在自动选取未开格样本阶段。16 像素截图中，608 个未开格全部被前景提取器检出了笔画，圆角、渐变与阴影仍会干扰皮肤标定。[新皮肤逐盘结果](tile_small_holdout.json) · [Caldera 逐盘结果](tile_caldera_holdout.json)

在已安装 Chrome 和报告所列字体的 Windows 环境中，可以从当前权重继续训练。复现本轮时，将 `--init` 和 `--baseline` 指向训练报告中 SHA-256 以 `abd046ef` 开头的上轮权重。Caldera 对照支持通过 `--caldera` 指定报告中对应提交的本地检出目录。

```powershell
python -m experiments.train_tile_vision --init models/tile_vision.pt --samples 60000 --browser-samples 14000 --board-screens 1152 --epochs 12 --lr 0.00032 --out reports/local/tile_vision.pt --report reports/local/tile_vision.json
python -m experiments.benchmark_tile_skins --weights reports/local/tile_vision.pt --baseline models/tile_vision.pt --split holdout --diagnose --report reports/local/small_replay.json
python -m experiments.evaluate_small_boards --weights reports/local/tile_vision.pt --baseline models/tile_vision.pt --report reports/local/small_holdout.json
```

### 圆角格面和跨游戏验证

Caldera 的 16 像素格包含 3 像素间隙。旧版从裁切边缘取单一底色，圆角交界、格面明暗变化和内阴影都会进入笔画图。608 个实际未开格中，单独关闭圆角、渐变或阴影时，旧版均认出 0 个无笔画格面。三项同时关闭后认出 532 个。原始截图右下角还叠有游戏的半透明缩放控件。新版在原 24 张上正确分离出 1,644/1,824 个未开格，剩余 180 格全部落在受控件影响的像素区域。[16 像素原图](../tests/fixtures/caldera-occluded-16.png) · [同局无遮挡对照](../tests/fixtures/caldera-clean-16.png)

当普通标定失败，新版会在棋盘的两种方格奇偶位置分别查找跨行、跨列重复的无字格面，用已确认的数字区分已开面与未开面，再减去对齐的格面像素。用 512 张自制圆角棋盘截图继续训练，覆盖 23 种字体、14 至 28 像素格宽，共提取 20,276 个带标签的符号。数字和旗子仍使用 0.995 的接受阈值。[训练记录](tile_surface_training.json)

| 同一批截图，给出紧贴棋盘的选区和行列数，自动拟合格线 | 上版整盘全对 | 新版整盘全对 |
|---|---:|---:|
| Caldera 原图，缩放控件可见 | 0/24 | 0/24 |
| Caldera 相同局面，只隐藏控件 | 0/24 | 24/24 |
| 两款未参与训练的真实游戏，三种皮肤 | 7/36 | 9/36 |
| 上轮保留的四种自制皮肤 | 59/128 | 67/128 |

独立游戏使用每款四个实际局面，每个局面渲染三个尺寸，半数局面已插旗。给定准确格线时新旧两版均读对 18/36，新版 36 个旗子全部拒读，各尺寸合计 741 个数字全部认对。自动拟合模式的 16 像素子集为 1/12。一次格线拟合超出画面的旧版异常在新版中按拒读处理。这一修正没有增加读对数。[Minimal 游戏源码](https://github.com/Hoangnguyenhuu12/Minesweeper-Game/tree/5d481f2972763b677a3844cfe05beafb1f027010) · [Butler 游戏源码](https://github.com/michaelbutler/minesweeper/tree/7ea40f528657005c7c0e6c6f8001cd2aa75df505)

上轮 128 张中的 108 个数字 6 继续全对，旗子仍为 330 格正确、2 格拒读。数字新认对 236 格，原先认对的 5 个数字 2 和 9 个数字 5 转为拒读。Caldera 带遮挡原图的旗子从 24/48 降到 20/48，移开控件后由 36/48 升到 48/48。逐盘报告包含每张图的像素与标签摘要、新旧读盘器的代码和模型摘要以及逐格配对结果。[验证报告](tile_surface_validation.json)

复现时，`--baseline-root` 指向完整上版代码及其 `models` 目录。`--capture` 可用以上两个游戏和 [Caldera](https://github.com/platret/caldera-minesweeper/tree/902e5142a2f56f711572deefd4877b2756a26b78) 的固定版本重新渲染评测图片。

```powershell
python -m experiments.train_tile_vision --seed 914201 --samples 9600 --browser-samples 2400 --board-screens 512 --keycaps --init .nexa/surface-baseline/models/tile_vision.pt --epochs 5 --lr 0.00024 --retain-init 0.12 --out reports/local/keycaps.pt --report reports/local/keycaps-training.json
python -m experiments.evaluate_tile_surfaces --frames .nexa/surface-data --capture --caldera .nexa/caldera-holdout --minimal .nexa/independent-game --butler .nexa/butler-game --baseline-root .nexa/surface-baseline --report reports/local/keycaps-validation.json
```

视觉测试使用独立绘制的字形、斜边、分隔线和抗锯齿棋盘。四种主题合计 1,920 个未开格全部认对，252 个已开测试格中有 251 个通过置信门槛，通过者全部正确。纯色、噪声、错误行数、无格线与低对比度图共五类均被拒绝。早期探针测得 480 格读盘约 20.4 毫秒，耗时会随机器和皮肤而变。[识别探针](perception_probe.txt) · [视觉测试](../tests/test_perception.py)

紧贴边缘的像素格线在测试中最大误差为 0.32 像素，抗锯齿格线为 0.04 至 0.97 像素。识别时从每边向内收约 14% 再取字形。格线需填满选区，否则可能整整错开一格。`minesweeper.online` 的回归样本来自一盘实际的半开棋局，在三档缩放下核对全部 81 格。[实盘读盘回归](../tests/test_online_capture.py)

执行器支持开格、标旗、中键和左右键组合，并检查落子后目标格是否发生了允许的变化。零格会连锁展开，因此一次点击可以多开格子。[双键测试](../tests/test_chording.py) · [输入验证](../tests/test_executor.py)

```console
python -m pytest -q
python -m experiments.perception_probe
python -m experiments.executor_probe
```
