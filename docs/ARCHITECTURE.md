# 新代码架构

本文件描述新 PyTorch 代码的**结构**：模块分工、数据流、接口约定和不变量的测试归属。旧 TF1 代码见 [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md)，阶段与任务编号见 [ROADMAP.md](../ROADMAP.md)。

阶段 0 的 MovieLens 基线主表共用 8:2 物品划分与 0.2.1 的冻结 CTR 底座。1,058 部老电影中，846 部用于底座预训练，191 部用于元训练，21 部用于元验证。属性组按元验证选点后加载生成器，随机组按种子初始化新电影向量。两组共用 0.4.1 的三轮反馈，在 1,127 部测试电影各自累计获得 0、20、30、40 条交互时，对同一最终集评分。0.7 按测点汇总 AUC、按用户加权的 GAUC 和 logloss。历史 9:1 回放及其配置见 §3.7–3.8。

---

## 1. 模块地图

| 路径 | 职责 | 引入任务 | 状态 |
|---|---|---|---|
| `scripts/convert_movielens.py` | 读取旧 TFRecord，输出按用途分开的样本 NPZ、物品元数据表和清单 | 0.1 | 已实现 |
| `src/coldstart/data/schema.py` | 统一定义特征槽位、样本划分（split）及各划分的允许用途（purpose），包括三轮反馈的更新权限 | 0.1、0.4、0.5 | 已实现 |
| `src/coldstart/data/movielens.py` | 加载 NPZ 和物品表，为底座训练与元训练提供按已验证电影清单筛选的 Dataset | 0.1、0.4 | 已实现 |
| `src/coldstart/models/base_dnn.py` | 按 schema 对槽位池化，支持传入外部电影向量，经同一 MLP 输出 logit | 0.1、0.2 | 已实现 |
| `scripts/train_base.py`、`configs/base_*.yaml` | 运行合成冒烟或真实底座预训练，保存权重、配置和重载记录 | 0.1、0.4 | 已实现 |
| `src/coldstart/data/splits.py`、`scripts/prepare_holdout.py` | 生成和核验阶段 0 主表的 8:2、历史 9:1 与诊断用 7:3 物品清单，统计各划分的邻居覆盖 | 0.4、0.2.1、0.2.2 | 已实现 |
| `src/coldstart/data/splits.py`、`scripts/prepare_warm_arrivals.py` | 按测试电影核对 A/B 的交互键，固定 B 的两组成员，发布三轮反馈及绑定本次物品划分的清单 | 0.5、0.4.1 | 已实现 |
| `src/coldstart/data/meta_tasks.py` | 按电影 ID 配对伪新电影的 A/B，校验反馈，组织嵌套的 85、191、296 部训练名单与共同的 21 部验证名单 | 0.2、0.2.1、0.2.2 | 已实现 |
| `src/coldstart/data/visible_hist.py` | 从一部电影已开放的交互中提取正反馈用户，供 A 上校准及后续逐轮更新复用 | 0.2 | 已实现 |
| `src/coldstart/models/generators/attribute.py` | 用电影属性或共享参数生成冷初值，再以可见正反馈校准已适配的电影向量 | 0.2 | 已实现 |
| `src/coldstart/train/meta.py` | 提供逐片一步适配、正反馈均值和外部向量评分。元验证可对同一份 B 返回 cold 和 A 适配校准后的预测 | 0.2、0.3、0.2.1 | 已实现 |
| `scripts/train_meta.py`、`configs/meta_training.yaml`、`configs/meta_train_size*.yaml` | 运行元训练，按元验证损失选择权重。8:2 与 7:3 诊断均保存各检查点的逐行预测和各步抽到的电影 | 0.2、0.2.1、0.2.2 | 已实现 |
| `scripts/report_meta_size.py` | 核验诊断运行的逐行预测、底座和预算，按种子比较同底座的两种训练规模，并以共同的 191 部组比较 7:3 与 8:2 | 0.2.1、0.2.2 | 已实现 |
| `src/coldstart/eval/warmup.py` | 从属性初值或随机初值出发，逐片适配并在完整最终集按源行序评分，随后开放下一轮反馈 | 0.3、0.6.1 | 已实现 |
| `scripts/evaluate_warmup.py`、`configs/test_warmup*.yaml`、`configs/warmup_random*.yaml` | 核对底座、物品与反馈清单，按方法加载已选属性权重或按种子生成随机初值，保存四测点 logits | 0.3、0.6.1、0.4.1 | 已实现 |
| `src/coldstart/eval/metrics.py` | 用按行对齐的标签、logits 和用户 ID 计算单个测点的指标及用户覆盖数 | 0.7 | 已实现 |
| `scripts/report_metrics.py`、`configs/metrics_attribute*.yaml`、`configs/metrics_random*.yaml` | 核对回放来源与预测行序，按测点汇总一个方法在多个种子下的结果 | 0.7、0.6.1 | 已实现 |
| `src/coldstart/models/generators/` | 扩充 GME-P/G/A、MWUF 和 CVAR 的冷启动模块 | 0.6.2–0.6.4 | 规划 |
| `src/coldstart/semantic_id/` | 冻结内容编码、RQ-VAE 训练与语义 ID 分配 | 阶段 1 | 规划 |
| `src/coldstart/models/calibration.py` | warm-up 校准：早期用户聚合 + scaling / shifting | 阶段 2 | 规划 |

## 2. 数据流

```
旧 TFRecord（只读）
  └─ convert_movielens.py ──▶ artifacts/movielens/（gitignore）
                                ├─ 六份样本 NPZ（每种用途一份，见 §3.1）
                                ├─ items.npz（物品元数据表，见 §3.2）
                                └─ manifest.json（源文件、用途、行数）
合成冒烟数据 ─▶ MovieLensDataset ─▶ train_base.py / BaseDNN ─▶ runs/0.1-smoke/

历史 9:1：base_candidate + meta_a/b 的电影 ID + items.npz
  └─ prepare_holdout.py ─▶ artifacts/holdouts/0.4/{holdout.json, neighbors.json}
base_candidate + holdout.json ─▶ base_train ─▶ train_base.py / BaseDNN ─▶ runs/0.4-base/
meta_a/b + holdout.json + items.npz ─▶ 按电影配对 A/B，固定 85 部训练、21 部验证
  └─ 属性 → 初值 → A 上适配 → A 正反馈校准 → 冻结底座对 B 评分
      └─ 训练电影的 B 损失更新共享模块，验证电影的 B 损失用于选权重 ─▶ runs/0.2-*/

同源老电影 ID ─▶ prepare_holdout.py --ratio 8:2 ─▶ artifacts/holdouts/0.2.1/
  ├─ 846 部底座电影的候选交互 ─▶ train_base.py ─▶ runs/0.2.1-base/
  └─ 212 部伪新电影的 A/B + 新底座 ─▶ train_meta.py（85 或 191 部训练，共用 21 部验证）
      └─ 六份 validation.npz + 同源元验证 B ─▶ report_meta_size.py ─▶ runs/0.2.1-meta-size/

同源老电影 ID ─▶ prepare_holdout.py --ratio 7:3 ─▶ artifacts/holdouts/0.2.2/
  ├─ 741 部底座电影的候选交互 ─▶ train_base.py ─▶ runs/0.2.2-base/
  └─ 317 部伪新电影的 A/B + 7:3 底座 ─▶ train_meta.py（191 或 296 部训练，共用原 21 部验证）
      └─ 六份 7:3 运行 + 三份 8:2 的 191 部运行 + 同源元验证 B ─▶ report_meta_size.py ─▶ runs/0.2.2-meta-size/

warm_a/b + 8:2 清单中的 test_movies ─▶ prepare_warm_arrivals.py ─▶ artifacts/arrivals/0.4.1/
  └─ warm_1.npz、warm_2.npz、warm_3.npz 和绑定 8:2 物品清单的 manifest.json

测试电影属性 + 0.2.1 用 191 部电影训练的属性生成器（重现所选步元验证预测） ─▶ 冷初值
  └─ warm_1 → warm_2 → warm_3，每轮新增反馈更新适配向量，累计正反馈校准本轮评分向量
测试电影清单 + 初始化种子 ─▶ 每片一个随机冷初值
  └─ warm_1 → warm_2 → warm_3，每轮新增反馈更新适配向量，直接用于本轮评分
冷初值及三轮评分向量 + final_eval 的交互特征 + runs/0.2.1-base/weights.pt
  └─ evaluate_warmup.py ─▶ runs/0.4.1-attribute-n191-s<种子>/ 或 runs/0.4.1-random-s<种子>/ 下的 logits.npz
各种子的四测点 logits、回放记录 + 同源最终集的标签与用户 ID
  └─ report_metrics.py ─▶ runs/0.4.1-attribute-n191/metrics.json、runs/0.4.1-random/metrics.json
```

## 3. 关键接口与约定

### 3.1 数据用途（split）

| 用途 | 来源文件 | 行数 | 允许的用法 |
|---|---|---:|---|
| `base_candidate` | `data/big_train_main.tfrecord` | 765,669 | 经 0.4 物品留出后才能训练底座 |
| `meta_a`、`meta_b` | `data_with_hist/train_oneshot_{a,b}_w_ngb_hist.tfrecord` | 21,160 ×2 | 0.4 按伪新电影筛选后，分别用于元训练 support / query |
| `warm_a`、`warm_b` | `data_with_hist/test_oneshot_{a,b}_hist.tfrecord` | 22,540 ×2 | 仅 `partition`，供 0.5 划分到达批次 |
| `warm_1`、`warm_2`、`warm_3` | `artifacts/arrivals/0.4.1/warm_{1,2,3}.npz` | 22,540 / 11,270 / 11,270 | 仅 `warm_update`，每次读取一轮新增反馈（见 §3.5） |
| `final_eval` | `data_with_hist/test_test_w_ngb_hist.tfrecord` | 123,787 | **只用于评分**。任何训练、更新、早停入口收到它都要报错 |

转换器按源文件行序写出 `<split>.npz`，含 `label`（uint8，形状 `[N]`，值为 0/1）和 `features`（int32，形状 `[N, 16]`，0 为填充）。`manifest.json` 的 `splits[split]` 记录 `source` 和 `rows`。旧 `hist` 不转换，邻居 ID 进入物品表。

`MovieLensDataset(root, split, purpose, *, holdout_path=None)` 按用途校验访问权限、行数、字段和取值，每条返回 `(features: torch.long, label: torch.float32)`。以下三个建模入口必须传入 `holdout.json` 路径。Dataset 用当前源文件的电影 ID、物品表和清单中的种子重算分组，核对清单后按原始行序返回该组的全部交互。[数据读取实现](../src/coldstart/data/movielens.py)

| split / purpose | 样本来源 | 返回的电影 |
|---|---|---|
| `base_train / base_train` | `base_candidate.npz` | 底座组 |
| `meta_a / meta_support` | `meta_a.npz` | 伪新组 |
| `meta_b / meta_query` | `meta_b.npz` | 伪新组 |

划分入口以 `partition` 用途读取完整候选集、元训练 A/B 或测试侧 A/B。建模入口只允许以 `final_eval / score` 读取最终集。物品划分、底座预训练和三轮反馈生成均独立于最终集。[用途映射](../src/coldstart/data/schema.py)

### 3.2 物品元数据表 `items.npz`

`load_items(root)` 返回由以下 int32 数组组成的字典。按 `movie_id` 排序，每部电影一行，覆盖全部 2185 部电影（1058 老 + 1127 新）：

- 属性：year、title ×5、genres ×5（取自样本中的物品侧槽位，每部电影恒定）
- `neighbors`：10 个邻居电影 ID，只有物品侧信息，不含邻居行里的用户槽位

已核实的数据事实（2026-11-28，全量解析 TFRecord）：邻居在每部电影内恒定，全部是老电影；11,270 条测试电影邻居行均为 `big_train` 中真实存在的（用户，老电影）交互，其用户均不是该测试电影在最终评估集中的用户。物品表只保留邻居电影 ID。原始选邻规则及其上架时可用性未经核实。测试电影的邻居只存在于 `final_eval` 源文件中，由转换脚本抽取到物品表。后续模型从物品表查邻居。

### 3.3 特征槽位与模型

- 槽位由 `schema.py` 统一定义：6 个单值槽位（user、movie、gender、age、occupation、year），2 个 multi-hot 槽位（title、genres，各 5 位，0 为填充）。共享 `11135 × 10` embedding 表。
- `BaseDNN.forward(features, *, movie_embedding=None) -> logits` 为每条交互输出一个 logit。默认从共享表取得所有槽位。传入形状为 `[交互数, embedding_dim]` 的电影向量时，用它替换该行的 movie 槽，其余槽位按原规则池化。0.2 与 0.3 均在冻结底座上用该接口适配临时电影向量并评分。[底座实现](../src/coldstart/models/base_dnn.py)
- 阶段 1 将语义 ID 作为新增槽位加入 schema，并带新槽位重新预训练底座（见 ROADMAP 2.1 第 5 点）。阶段 2 的流式校准网络使用已到达的反馈修正电影向量。

### 3.4 配置与运行产物

在仓库根目录执行下列命令生成可复用的物品划分及邻居统计。CLI 核对候选集与元训练 A/B 的老电影 ID 集合一致，再一次发布两份 JSON。同样输入可重复执行。

```bash
.venv/bin/python scripts/prepare_holdout.py --root artifacts/movielens --ratio 8:2 --output artifacts/holdouts/0.2.1 --split-seed 42
```

| 派生产物 | 内容与使用者 |
|---|---|
| `artifacts/holdouts/0.4/holdout.json` | `version`、`algorithm`、`split_seed` 及升序的 `base_movies`、`pseudo_movies`、`test_movies`。固定种子 42 对排序后的老电影 ID 做 PCG64 置换，得到 952 部底座电影和 106 部伪新电影。测试组为物品表中其余 1127 部电影。历史 9:1 运行使用此清单，由同一入口以 `--ratio 9:1 --output artifacts/holdouts/0.4` 生成。 |
| `artifacts/holdouts/0.4/neighbors.json` | 分 `pseudo`、`test` 两组记录每部目标电影的可用邻居位置数、0 至 10 个可用邻居的电影数分布，以及落入伪新组的位置数、总位置数和占比。此表记录历史 9:1 底座的邻居覆盖。原始邻居名单保存在物品表中。 |
| `artifacts/holdouts/0.2.1/holdout.json`、同目录 `neighbors.json` | 阶段 0 正式入口使用上述命令生成。清单使用 `version: 2` 和 `ratio: "8:2"`，包括 846 部底座、212 部伪新和原 1127 部测试电影。同一清单用于筛选底座和元训练交互、生成三轮反馈并核对回放输入。GME 的可用邻居位置按这 846 部底座电影统计。 |
| `artifacts/holdouts/0.2.2/holdout.json`、同目录 `neighbors.json` | 同一入口指定 `--ratio 7:3 --output artifacts/holdouts/0.2.2` 后生成。清单为 `version: 2`、`ratio: "7:3"`，含 741 部底座电影、317 部伪新电影与原 1127 部测试电影。新增留出的 105 部电影全部来自 8:2 的底座组。 |

`scripts/train_base.py --config <yaml> --run-dir <目录>` 使用同一 Dataset、DataLoader 和底座完成训练与权重重载。两种配置共用 `seed`、`batch_size`、`learning_rate`。合成冒烟配置指定 `data.split: synthetic_smoke`、`data.rows` 和 `steps`。真实底座配置指定 `data.split: base_train`、`data.root`、`data.holdout_path` 和 `epochs`，每轮完整遍历底座组交互并保留尾批。[冒烟配置](../configs/base_smoke.yaml) · [8:2 底座配置](../configs/base_holdout_82.yaml)

训练目录含 `config.yaml`、`weights.pt`（可直接载入 `BaseDNN` 的 state dict）及 `metrics.json`。指标记录代码提交、训练种子、实际行数、训练样本数、更新步数、训练 BCE 和重载检查。真实底座另存已验证的 `holdout.json` 副本，将其 SHA-256 记入指标。阶段 0 主表从 `runs/0.2.1-base/weights.pt` 加载同一份冻结权重。历史 9:1 权重位于 `runs/0.4-base/weights.pt`。[实验登记表](EXPERIMENTS.md) · [历史底座配置](../configs/base_holdout.yaml)

### 3.5 测试电影的三轮反馈

在仓库根目录运行以下命令生成正式反馈目录 `artifacts/arrivals/0.4.1/`。CLI 从 8:2 物品清单取得 `test_movies`，核对 A、B 各自恰好覆盖这些电影，每部各有 20 个互异的用户，且两批按（用户，电影）互斥。三轮共用以下划分，不依赖标签或训练种子。[生成入口](../scripts/prepare_warm_arrivals.py) · [划分约定](DECISIONS.md#05-测试电影的反馈到达批次)

```bash
.venv/bin/python scripts/prepare_warm_arrivals.py --root artifacts/movielens --holdout-path artifacts/holdouts/0.2.1/holdout.json --output artifacts/arrivals/0.4.1
```

| 测点 | 本轮读取 | 每部电影新增 / 累计交互 |
|---|---|---:|
| cold | 无反馈文件，历史为空 | 0 / 0 |
| warm-1 | `warm_1.npz`，A 的全部交互 | 20 / 20 |
| warm-2 | `warm_2.npz`，按固定哈希顺序排在前十位的 B 用户 | 10 / 30 |
| warm-3 | `warm_3.npz`，B 的其余十位用户 | 10 / 40 |

三份 NPZ 与 §3.1 的转换样本格式相同，各轮保留来源文件的相对行序。目录内的 `manifest.json` 记录 `algorithm`（`gme-warm-v1`）、整份物品划分文件的 `holdout_sha256`，以及每个 `splits[split]` 的 `source`、`rows`、`rows_per_movie`。四个文件整体发布，相同输入可复跑。历史反馈目录 `artifacts/arrivals/0.5/` 绑定 9:1 清单。两种划分的测试电影列表相同，三份 NPZ 逐字节相同，各自的反馈清单记录对应物品划分的摘要。

例如，`MovieLensDataset("artifacts/arrivals/0.4.1", "warm_2", "warm_update")` 从清单和第二轮文件读取当轮新增的 11,270 条交互。0.3 依序开放这些批次，逐片适配和评分的接口见 §3.7。0.5 的独立验收只取最终集的交互键，核对三个批次和最终集共四组均无重复，六个两两交集均为空。[协议测试](../tests/test_warm_arrivals.py)

### 3.6 伪新电影的元训练与验证

`load_meta_tasks(root, holdout_path)` 用 §3.1 的两个建模入口加载伪新电影 A/B，返回按电影 ID 索引的 `MovieTask`。每部有 11 个上架属性 ID（year、title ×5、genres ×5）和两组互斥用户的反馈，每组含 20 行特征与标签。阶段 0 使用 8:2 的 191 部元训练和 21 部元验证电影，各训练种子复用同一份名单（见 §3.9）。历史 0.2 诊断在原 85 部训练名单上分别取前 25、50 或 85 部。[电影任务与划分](../src/coldstart/data/meta_tasks.py)

| 接口 | 输入与输出 |
|---|---|
| `MetaGenerator.initial(attributes, embedding)` | 每部电影接收一行属性 ID。属性模式对三槽分别掩掉填充、求和，再线性映射成 10 维电影向量。共享初值模式为各片提供同一个可学习初值。 |
| `positive_users(features, labels)`、`MetaGenerator.calibrate(adapted, history_means)` | 前者接收一部电影已开放的反馈，返回去重的正反馈用户 ID。调用方取其冻结用户向量均值，空历史取零。后者为每部电影的适配向量加上该均值的线性投影。 |
| `score_tasks(backbone, generator, tasks, inner_lr, *, training)` | 冻结底座以每片的初值计算 A logits，按该片 A 的平均损失适配一步，再用 A 正反馈校准、对 B 评分。返回初值、适配值、校准值、历史均值与两组 logits。元训练保留适配梯度的计算图。元验证仅对临时电影向量求 A 梯度。 |
| `query_loss(scores, tasks)` | 用评分完成后的 B logits 与 B 标签计算平均二元交叉熵。训练电影的损失用于更新共享模块，验证电影的损失用于选择检查点。 |

`scripts/train_meta.py --config configs/meta_training.yaml --run-root runs` 复现 0.2 在 9:1 底座上的元训练，加 `--smoke` 可在同一数据和底座上验证重载。当前 8:2 主表的属性生成器来自 §3.9 的 191 部运行。配置用 `data_root`、`holdout_path`、`base_run` 指向三个输入，用 `split_seed` 固定验证名单，`groups`、`seeds`、`batch_size`、`inner_lr`、`learning_rate` 和 `checkpoints` 确定每组训练预算。入口核对底座预训练记录与当前电影清单的摘要。[正式配置](../configs/meta_training.yaml) · [训练入口](../scripts/train_meta.py)

每个 `runs/<实验ID>/` 内，`config.yaml` 和 `movies.json` 记录实际配置与训练、验证名单。`weights.pt` 保存元验证损失最低检查点的 `MetaGenerator` 权重，搭配相同的底座即可给新任务评分。`metrics.json` 记录代码提交、底座与清单的 SHA-256、各步电影 ID、初值参数梯度范数和适配距离、检查点损失与重载检查结果。[实验登记表](EXPERIMENTS.md)

### 3.7 测试电影的四测点回放

`replay(backbone, generator, test_movies, data_root, arrivals_root, inner_lr, *, batch_size=512, random_seed=None)` 在传入的冻结底座上为清单中的测试电影评分。传入冻结的属性生成器时，用物品表的年份、片名、类型生成冷初值。传入 `generator=None` 和 32 位无符号整数 `random_seed` 时，按清单中电影 ID 的升序从均值 0、标准差 0.01 的正态分布各抽一个向量，抽样使用专属的 CPU 随机数生成器。两种方法 cold 的历史都为空。每完成一次完整最终集评分就产出一个 `ReplayPoint`，调用者继续迭代时才打开下一轮新增反馈。[回放接口](../src/coldstart/eval/warmup.py)

| `ReplayPoint` 字段 | 顺序、形状与用途 |
|---|---|
| `count` | 每部电影累计开放的交互数，依次为 0、20、30、40。 |
| `adapted` | 按测试电影 ID 升序排列，形状为 `[电影数, embedding_dim]`。cold 时为该方法的初值，随后是用当轮新增全部正负反馈进行一次逐片梯度更新所得的向量。下一轮从该向量继续。 |
| `history_means`、`scoring_vectors` | 均与 `adapted` 同形、同行。前者取该片累计已开放的正反馈用户向量均值，空历史取零。后者用于本测点评分。随机组直接取 `adapted`，属性组再加上历史均值的线性投影。 |
| `logits` | 形状为 `[最终集交互数]`。按 `final_eval` 的原始行序用交互特征和本轮评分向量计算，保留尾批。 |

0.2 与 0.3 共用 `adapt_one_step` 和 `positive_user_mean`。前者用每部电影本批交互的平均 BCE 算一步梯度，后者接收单片已开放的交互。0.3 的三轮梯度分别使用 20、10、10 条新增反馈，每轮历史则覆盖累计 20、30、40 条。步长沿用已选元训练配置中的 0.1。各片状态保存在本次回放的临时张量中，底座共享表、MLP、属性生成器及校准层全程冻结。[共用适配接口](../src/coldstart/train/meta.py) · [决策依据](DECISIONS.md#03-测试电影的纯冷输入与逐轮更新)

`scripts/evaluate_warmup.py --config <配置> --run-root runs` 读取 `data_root`、`arrivals_root`、`holdout_path` 和 `base_run`。正式配置指定 `holdout_ratio: "8:2"`，与物品清单的比例一致。回放核对底座和反馈清单中记录的物品划分摘要。种子固定为 123、456、789，`batch_size` 控制最终集评分批量。[回放入口](../scripts/evaluate_warmup.py)

| 阶段 0 主表 | 冷初值与种子的用途 | `run_prefix` |
|---|---|---|
| 属性生成器 | `configs/test_warmup_82.yaml` 读取 `meta_run_root/<meta_run_prefix>-s<种子>/`，其中 `meta_run_prefix` 为 `0.2.1-attribute-n191`。每个种子对应一份已选权重。 | `0.4.1-attribute-n191` |
| 随机初始化 | `configs/warmup_random_82.yaml` 以 `method: random` 按种子生成测试电影初值，`inner_lr: 0.1` 用于三轮适配。 | `0.4.1-random` |

8:2 属性回放用 `make_extended_meta_split` 重建 191/21 名单，核对生成器的种子、底座与划分摘要，以及 440 次外层更新、1,700 部次的训练预算。按适配后验证 B 的 logloss 取最低检查点，并列取最早。加载选中权重后，在 21 部元验证电影的同一批 420 条 B 上，分别复算 cold 与开放 A 后的 logits，与训练时归档的该步预测逐值比对。随后才用这份权重回放测试电影。[属性配置](../configs/test_warmup_82.yaml) · [随机配置](../configs/warmup_random_82.yaml) · [元验证预测格式](#39-元训练电影数的独立诊断)

正式回放目录为 `runs/<run_prefix>-s<种子>/`，加 `--smoke` 时以首个种子完成四测点，输出到 `runs/<run_prefix>-smoke/`。每个目录包含可复跑的 `config.yaml` 和 `logits.npz`。后者的 `counts` 标记四个测点，`logits` 形状为 `[4, 123787]`，每一行都与同一最终集对齐。`metrics.json` 记录代码提交、种子、底座权重、物品清单、批次清单与最终集的摘要，以及各测点的电影数、交互数、有限性和 logits 摘要。属性组另记生成器权重摘要、元验证选中步数和已复核的验证预测文件摘要（`validation_sha256`）。随机组记录抽样分布、零次元训练与三次逐片适配。[实验登记表](EXPERIMENTS.md)

历史配置省略 `holdout_ratio` 时默认 9:1。`test_warmup.yaml` 加载 `0.2-attribute-n85-s<种子>`，回放写入 `runs/0.3-attribute-n85-s<种子>/`，冒烟写入 `runs/0.3-smoke/`。`warmup_random.yaml` 的正式与冒烟输出分别为 `runs/0.6.1-random-s<种子>/` 和 `runs/0.6.1-random-smoke/`。[历史属性配置](../configs/test_warmup.yaml) · [历史随机配置](../configs/warmup_random.yaml)

### 3.8 四测点指标报告

`compute_metrics(labels, logits, user_ids)` 接收同一训练种子、同一测点的三个等长一维数组，返回 `auc`、`gauc`、`logloss`、`rows`、`valid_users`、`total_users` 和 `undefined`。AUC 对正负样本同分计半分。GAUC 对同时有正负样本的用户按评估交互数加权。logloss 对全部交互取平均。缺少正负样本对的 AUC 或 GAUC 返回 `None`，`undefined` 按指标名给出原因。[指标实现](../src/coldstart/eval/metrics.py) · [计算口径](DECISIONS.md#2026-11-29--07-评估指标与物品热度分组)

`scripts/report_metrics.py --config <配置> --run-dir <报告目录>` 读取 YAML 中的 `method`、`data_root` 和 `runs`。每项运行的 `seed`、`run_dir` 指向 §3.7 的预测及记录。入口以 `final_eval / score` 取得标签与用户 ID，核对最终集、预测摘要、测点顺序及各种子共用的底座、物品划分和反馈批次。8:2 主表的属性与随机报告分别写入 `runs/0.4.1-attribute-n191/` 和 `runs/0.4.1-random/`。比较两种方法时，还要核对两份报告的种子列表，以及底座权重、物品清单、反馈清单和最终集的 SHA-256。[报告入口](../scripts/report_metrics.py) · [8:2 属性报告配置](../configs/metrics_attribute_82.yaml) · [8:2 随机报告配置](../configs/metrics_random_82.yaml)

报告目录保存实际 `config.yaml` 及 `metrics.json`。JSON 中的 `runs[].points` 按种子保存四个测点的指标和覆盖数，`summary` 按测点保存 3–5 个种子的均值和样本标准差。加 `--smoke` 时只处理第一个种子，`summary` 为空。输入与已有结果一致时可以复跑，冲突时保留原报告。历史 9:1 的属性与随机报告分别位于 `runs/0.7-attribute-n85/` 和 `runs/0.6.1-random/`。[历史属性报告配置](../configs/metrics_attribute.yaml) · [历史随机报告配置](../configs/metrics_random.yaml) · [实验登记表](EXPERIMENTS.md)

### 3.9 元训练电影数的独立诊断

0.2.1 先用 `configs/base_holdout_82.yaml` 指向 §3.4 的 8:2 清单，训练一份供两种规模共用的冻结底座。对经源电影 ID 核验的清单，`make_extended_meta_split(holdout, split_seed=2026)` 重建种子 42 的原 9:1 伪新组。返回的训练名单以前 85 部原训练电影开头，再按 ID 升序追加 106 部。验证名单保留原 21 部及顺序。两组各片的 A、B 均有 20 条。[电影名单接口](../src/coldstart/data/meta_tasks.py) · [底座配置](../configs/base_holdout_82.yaml)

`train_meta.py` 读取 `configs/meta_train_size.yaml`，由 `experiment_id: "0.2.1"` 选择诊断，`movies_per_block: 85` 指定每 22 步处理的电影部次。两组均用 20 个预算块，每个种子各产生两次运行。四个检查点调用 `score_validation_queries(backbone, generator, tasks, inner_lr)`，返回两份形状为 `[电影数, 每片 B 行数]` 的 logits。cold 评分只使用上架属性产生的电影向量，随后用 A 全部反馈做一步适配、用 A 正反馈校准，再对同一批 B 评分。随机 cold 与 0.6.1 共用 `random_movie_vectors`，每个种子按 ID 升序为每部验证电影抽一个 10 维向量，两种训练规模共享这组预测。[诊断配置](../configs/meta_train_size.yaml) · [成对评分接口](../src/coldstart/train/meta.py) · [随机初值](../src/coldstart/eval/warmup.py)

| 运行产物 | 接口与用途 |
|---|---|
| `runs/0.2.1-base/` | 底座权重、8:2 清单副本与摘要、实际配置和训练记录，格式同 §3.4。 |
| `runs/0.2.1-attribute-n<85或191>-s<种子>/` | 配置、名单、选中权重和运行指标沿用 §3.6。`validation.npz` 的 `steps` 标明四个检查点。`cold` 和 `adapted` 的形状均为 `[4, 420]`，`random_cold` 为 `[420]`。`movie_ids`、`user_ids` 和 `labels` 标识同一批 B 的 420 行，按电影 ID 升序、片内 B 源行序排列。 |
| `runs/0.2.1-meta-size/metrics.json` | `report_meta_size.py` 从同源 `meta_b` 复核逐行标识与标签，核对清单、底座、训练覆盖和同种子的随机预测，复用 §3.8 的指标函数。报告保存逐种子曲线、固定第 440 步比较、按适配后 B logloss 最低且并列取最早的检查点比较，以及配对差值的均值和样本标准差。 |

**7:3 的训练与跨底座参照。** `configs/base_holdout_73.yaml` 和 `configs/meta_train_size_73.yaml` 使用 §3.4 的 7:3 清单。`experiment_id: "0.2.2"` 在同一个入口启用 191/296 部诊断。`make_extended_meta_split` 先恢复上述 191 部训练电影的顺序，再按 ID 升序追加新留出的 105 部。共同的 21 部验证电影沿用原名单。每个种子的 191 部组沿用 8:2 的全部批次。296 部组在 440 步的固定调度中用尚未出现的电影替换常规批次中有其他出场机会的电影，保留各块的单片尾批及 1,700 部次总预算。冒烟使用该调度的前缀。[底座配置](../configs/base_holdout_73.yaml) · [训练配置](../configs/meta_train_size_73.yaml) · [训练入口](../scripts/train_meta.py)

7:3 的底座存入 `runs/0.2.2-base/`，六次元训练存入 `runs/0.2.2-attribute-n<191或296>-s<种子>/`，产物字段与上表相同。`reference_config` 指向 8:2 的 `configs/meta_train_size.yaml`。报告读取三个原 191 部运行的预测及采样记录，按各自清单核对底座，并对齐训练名单、元训练超参、191 部组的每步电影 ID、验证交互行。输出 `runs/0.2.2-meta-size/metrics.json` 的 `reference` 保存 8:2 的来源与曲线。每个检查点的 `paired_deltas` 均记录两测点的三项 logloss 差值，即同一 7:3 底座上 296 减 191、同为 191 部时 7:3 减 8:2，以及 7:3 的 296 部减 8:2 的 191 部。各诊断的随机 cold 使用本实验的冻结底座。[报告入口](../scripts/report_meta_size.py) · [复现命令](plans/0.2.2-meta-train-size-73.md#复现命令)

8:2 与 7:3 的比例诊断都在 21 部伪新电影的验证 B 上评分。8:2 的 191 部组同时为阶段 0 主表提供属性生成器权重。主表按 §3.7–3.8 在 1,127 部测试电影的最终集上生成四测点报告。

## 4. 不变量与测试归属

| 不变量（[AGENTS.md](../AGENTS.md) §6） | 守护测试 | 状态 |
|---|---|---|
| 旧 `hist` 不进入建模数组 | `test_legacy_hist_is_excluded` | 已实现（0.1） |
| 训练入口拒绝 `final_eval` 与未留出的 `base_candidate` | `test_train_rejects_ineligible_splits` | 已实现（0.1） |
| 物品表恒定、邻居只含老电影、与源文件一致 | `test_item_table_matches_sources` | 已实现（0.1） |
| 源文件行序、特征、尾批完整；加载时校验建模字段 | `test_conversion_preserves_rows_and_fields`、`test_rejects_malformed_samples` | 已实现（0.1） |
| 最终集只能以评分用途打开 | `test_final_eval_rejects_non_scoring_access_before_io`、`test_train_rejects_ineligible_splits` | 已实现（0.1） |
| 槽位求和、零填充掩码、输出维度与可扩展槽位 | `test_base_dnn_slot_pooling_and_logits`、`test_base_dnn_uses_extended_slot_schema` | 已实现（0.1） |
| 冒烟训练的批次、loss、权重可复现，重载推理一致 | `test_seeded_smoke_and_checkpoint_reload` | 已实现（0.1） |
| 三组电影两两互斥并覆盖物品表，划分独立于标签及行序，建模按清单保留同源样本（§6.1） | `test_holdout_is_reproducible_and_label_independent`、`test_holdout_views_match_source_rows`、`test_modeling_requires_verified_holdout` | 已实现（0.4） |
| 物品划分与底座预训练独立于最终评分集（§6.5） | `test_holdout_does_not_open_final_eval`、`test_real_base_epoch_and_checkpoint_reload` | 已实现（0.4） |
| 邻居覆盖只计入底座组的 ID 向量 | `test_neighbor_coverage_counts_only_base_movies` | 已实现（0.4） |
| 底座按 epoch 遍历已留出数据，重载权重可复现 logits，复核所用清单摘要 | `test_real_base_epoch_and_checkpoint_reload`、`test_train_rejects_mixed_steps_and_epochs` | 已实现（0.4） |
| 每条交互所属轮次独立于标签、源行序与训练种子。各轮保留源样本及相对行序，每部累计 0 / 20 / 30 / 40 条（§6.2–3） | `test_b_assignment_uses_only_interaction_keys`、`test_arrival_views_match_source_rows` | 已实现（0.5） |
| 更新入口仅读取指定轮次，原始 A/B 仅供划分，异常输入或输出冲突保全已有产物 | `test_warm_update_reads_only_requested_round`、`test_arrivals_reject_invalid_sources` | 已实现（0.5） |
| 跨 9:1 与 8:2 划分的三份反馈文件逐字节相同，各反馈清单绑定对应的物品划分摘要（§6.3） | `test_82_arrivals_match_original_batches` | 已实现（0.4.1） |
| 三个到达批次与完整最终集按（用户，电影）互斥（§6.3） | `test_real_arrivals_are_disjoint_from_final_eval` | 已实现（0.5） |
| 元训练的 A/B 按片配对，训练与验证电影互斥，嵌套训练名单独立于标签和行序 | `test_meta_tasks_pair_by_movie`、`test_meta_tasks_reject_invalid_feedback`、`test_meta_movie_split_is_fixed_and_nested` | 已实现（0.2） |
| 外部向量只替换 movie 槽，每片的适配步长独立于同批电影数 | `test_movie_embedding_replaces_only_movie_slot`、`test_support_step_is_per_movie` | 已实现（0.2） |
| B 标签无法改变本次评分的电影表示或 logits，校准只聚合本片 A 正反馈（§6.4） | `test_visible_hist_uses_only_open_positive_users`、`test_query_labels_cannot_change_current_scores` | 已实现（0.2） |
| B 损失可跨一步适配更新生成器，冻结底座保留原权重。元验证不更新共享参数，最终集独立于元训练（§6.5） | `test_query_gradient_updates_generator_only_with_frozen_backbone`、`test_meta_validation_is_read_only`、`test_meta_training_uses_only_pseudo_feedback` | 已实现（0.2） |
| 各电影规模按同一预算训练，选中权重与底座可重载复现预测 | `test_meta_diagnostic_budget_and_reload`、`test_meta_training_uses_only_pseudo_feedback` | 已实现（0.2） |
| 8:2 清单与原 9:1 嵌套，默认清单逐字节复现，固定原 85/21 名单和训练与验证互斥 | `test_nested_82_holdout_preserves_original_split`、`test_82_holdout_rejects_changed_format_or_membership`、`test_extended_meta_split_keeps_original_movies` | 已实现（0.2.1） |
| 两种规模的正式采样均覆盖全部训练电影，预算同为 440 步、1,700 部次。元验证可独立于测试反馈和最终集运行，重载选中权重复现该步全部预测 | `test_meta_size_budget_and_coverage`、`test_meta_size_cli_saves_validation_and_reloads_without_test_files` | 已实现（0.2.1） |
| 验证 A 标签不能改变 cold 预测，验证 B 标签不能改变两测点预测。两种规模共用同种子的随机 cold 抽样 | `test_meta_validation_cold_and_adapted_visibility`、`test_validation_random_vectors_match_seeded_replay_distribution`、`test_meta_size_report_rejects_mismatched_evidence` | 已实现（0.2.1） |
| 固定步与选点均按种子配对，差值符号、样本标准差与 GAUC 覆盖可复算，报告拒绝底座、名单、预算或预测行序不符的运行 | `test_meta_size_report_pairs_seeds_and_checkpoints`、`test_meta_size_report_rejects_mismatched_evidence` | 已实现（0.2.1） |
| 7:3 清单保留 8:2 伪新组及原 191 部训练前缀、21 部验证电影、验证 A/B 行序 | `test_nested_73_holdout_preserves_82_movies`、`test_73_meta_split_extends_original_191` | 已实现（0.2.2） |
| 191 部组与 8:2 的采样逐步相同，296 部组覆盖全部电影，块内互异、尾批规模和总预算一致 | `test_73_movie_batches_cover_pool_at_fixed_budget` | 已实现（0.2.2） |
| 两底座在同一批验证 B 上按种子比较，核对 191 部名单、超参和逐步调度，三项差值都能从各自预测复算 | `test_73_report_pairs_sizes_and_backbones`、`test_73_report_rejects_incomparable_reference` | 已实现（0.2.2） |
| 8:2 属性回放重建 191/21 名单，所选权重重现该步的 cold 与适配后元验证预测，拒绝不匹配的底座、名单或检查点 | `test_replay_loads_82_attribute_checkpoint`、`test_82_replay_rejects_mismatched_generator` | 已实现（0.4.1） |
| 属性组的纯冷电影向量只依赖上架属性，反馈文件尚未开放时即可评分（§6.3–4） | `test_cold_uses_only_item_attributes` | 已实现（0.3） |
| 适配状态逐轮接续，评分向量只加一次累计历史校准。单轮适配与 0.2 一致，底座与生成器全程冻结（§6.4） | `test_warm_round_carries_uncalibrated_vector`、`test_warmup_preserves_model_weights` | 已实现（0.3） |
| 两种方法均在前一点评分后开放新批次。翻转未来反馈或最终标签时，对应测点的电影向量、历史和预测逐值相同（§6.2、§6.4–5） | `test_replay_reads_arrivals_in_order`、`test_future_feedback_cannot_change_prior_scores`、`test_final_labels_cannot_change_any_scores` | 已实现（0.3、0.6.1） |
| 每部电影的随机初值可复现，三轮评分使用当轮新增反馈适配后的向量，底座冻结，回放产物可直接计分 | `test_random_init_is_seeded_per_replay`、`test_random_warmup_matches_per_movie_gradient`、`test_random_replay_cli_writes_report_inputs` | 已实现（0.6.1） |
| 保存的预测保留测点和最终集行序，批次清单的物品划分必须与底座一致（§6.3、§6.5） | `test_saved_logits_keep_stage_and_row_order`、`test_warmup_config_rejects_mismatched_arrival_holdout` | 已实现（0.3） |
| 指标与手算结果一致，覆盖同分、单类用户、无定义指标和极端 logit（§6.6） | `test_metrics_match_hand_calculated_example`、`test_metrics_handle_ties_and_undefined_groups`、`test_logloss_is_stable_for_extreme_logits` | 已实现（0.7） |
| 预测与同源最终集按原行序、原测点配对，各种子共用底座、物品划分和反馈批次（§6.5–6） | `test_report_preserves_final_row_and_point_order`、`test_report_rejects_mismatched_evidence` | 已实现（0.7） |
| 逐种子计算后按测点汇总样本标准差，保留无定义指标和已有报告 | `test_report_aggregates_per_seed_with_sample_std`、`test_report_keeps_undefined_metrics_in_json`、`test_report_smoke_cli_repeats_and_preserves_conflicts` | 已实现（0.7） |
