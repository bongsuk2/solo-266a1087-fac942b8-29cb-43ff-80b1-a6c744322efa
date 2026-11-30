# 分布式梯度聚合 API（单训练任务）

多卡混合精度训练的单任务聚合服务。各卡把**平均梯度分片**和**本卡样本数**按训练步上报；
收齐所有可训练卡的所有可训练分片后，按样本数加权做一次 SGD 更新。任一卡上报当前步梯度溢出，
整步在所有卡上跳过，权重不变。

支持**分层微调**：负责人可在配置中启用分片冻结，并通过接口按当前步修改冻结名单；
冻结分片的权重保持不变，只有可训练分片参与梯度和权重发布。

纯 Python 实现：FastAPI + NumPy，无外部数据库，状态全部在进程内存中。

## 语义约定

| 主题 | 行为 |
| --- | --- |
| 乱序 | 上报可任意乱序，按 `(step, card_id, shard_id)` 归位 |
| 重传 | 同一卡同一片只计一次；重复上报返回 `duplicate`，先到的内容生效（first-wins） |
| 溢出 | 任一卡对当前步上报 `overflow=true`：清空本步缓冲、权重不变、立即推进到下一步 |
| 迟到旧步 | 属于旧步的普通分片一律拒绝（`409 stale_step`）；被跳过步的溢出通知保持幂等 |
| 未来步 | 上报步号大于当前步，拒绝（`409 future_step`），不影响当前状态 |
| 内存上限 | 内存只保留当前步可训练分片的分片，最多 `num_cards × 可训练分片数` 条；步进时整批释放 |
| 权重发布 | 每次 SGD 更新构造不可变新版本并原子切换；跳过步不发布新版本 |
| 下载快照 | `/weights` 在请求开始时拷贝当前最新整版权重，之后更新立即发布，无须等下载结束 |

分层微调（分片冻结）语义：

| 主题 | 行为 |
| --- | --- |
| 启用 | 配置中 `shard_freezing` 启用后生效；未启用时所有分片可训练，上报接受原格式（无标记） |
| 名单修改 | `POST /freeze`，必须携带**当前步号**；名单从本次修改起沿用，跨步保持，直到下次修改 |
| 步号不符 | `409 step_mismatch`；冻结全部分片 `409 all_shards_frozen`。两种拒绝都**不改变**本步任何进度 |
| 冻结分片 | 拒绝普通梯度与溢出通知（`409 frozen_shard`）；修改名单时立即**丢弃已收梯度** |
| 解冻分片 | 缓冲从空开始，并**轮换**报告标记；旧标记（含冻结前捕获的）失效 |
| 始终可训练的分片 | 保留已收梯度，原报告标记继续有效 |
| 上报标记 | `/status` 的 `trainable_shards` + `shard_tokens` 给出本步可训练分片及标记；`/submit` 的梯度与溢出通知都必须带有效标记 |
| 完成判定 | 可训练分片收齐各卡梯度即发布：按样本数加权 SGD 更新可训练分片，冻结分片权重照旧，发布整版权重 |
| 冻结时已收齐 | 修改名单后若剩余可训练分片已收齐，修改请求本身即发布，无须再等上报 |
| 溢出 | 有效溢出仍让所有卡跳过本步（权重不变）；冻结名单不受影响 |

加权聚合（每个可训练分片独立计算）：

```
agg[shard] = Σ_card gradient[card,shard] * sample_count[card] / Σ_card sample_count[card]
w_new      = w_published - learning_rate * agg      (仅更新可训练分片的切片)
frozen     = w_published                            (冻结分片的切片保持不变)
```

## 本地配置

配置文件路径由环境变量 `AGG_CONFIG_PATH` 指定，默认 `config/task.json`：

```json
{
  "num_cards": 4,
  "shard_size": 2,
  "learning_rate": 0.1,
  "initial_weights": { "values": [1.0, 2.0, 3.0, 4.0] },
  "shard_freezing": { "enabled": false, "frozen_shards": [] }
}
```

- `num_cards`：卡数（正整数）
- `shard_size`：每个分片长度（正整数；权重总长度必须能被它整除）
- `learning_rate`：学习率（正数）
- `initial_weights`：初始权重，三种写法
  - `{"values": [...]}`：直接给一维数组
  - `{"shape": 100, "fill": 0.0}`：按形状和填充值生成
  - `{"file": "weights.npy"}`：从相对/绝对路径的 `.npy` 文件加载（相对配置文件目录）
- `shard_freezing`（可选）：分片冻结开关，默认 `false`（未启用）
  - `true`：启用，初始无冻结分片
  - `{"enabled": true, "frozen_shards": [1]}`：启用并指定初始冻结分片
  - `[0]`：等价于启用并冻结分片 `0`
  - 冻结全部 `num_shards` 个分片视为非法配置；启用与否也可用顶层
    `freezing_enabled` / `shard_freezing_enabled` 指定

## 启动

### Docker Compose

```bash
docker compose up --build
```

配置目录以只读卷挂载进容器，改卡数/权重/分片/学习率后重启即可，无需重新构建镜像。
单 uvicorn worker 是有意为之：任务状态在进程内存中，多 worker 会各自持有独立状态。

### 本地运行

```bash
pip install -r requirements.txt
AGG_CONFIG_PATH=config/task.json uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动后交互文档在 `http://localhost:8000/docs`。

## API

### `POST /submit`

上报一个梯度分片或一次溢出通知。

普通分片：

```json
{
  "step": 0,
  "card_id": 2,
  "shard_id": 0,
  "sample_count": 128,
  "gradient": [0.13, -0.07],
  "token": "9f3c1a7e2b4d5086"
}
```

溢出通知（`gradient` / `sample_count` 可省略）：

```json
{
  "step": 0,
  "card_id": 2,
  "shard_id": 0,
  "overflow": true,
  "token": "9f3c1a7e2b4d5086"
}
```

`token` 是该分片当前步的**报告标记**，从 `GET /status` 获取。启用分片冻结时，
普通梯度与溢出通知都必须携带对应分片的有效标记；未启用时该字段被忽略，
上面的载荷去掉 `token` 即为原格式。标记也接受 `report_token` / `shard_token`
/ `marker` 等别名。

响应 `200`，`status` 取值：

- `accepted`：分片已收，本步尚未齐
- `duplicate`：重复上报，原内容保留
- `updated`：本步所有可训练分片已收齐，已完成一次加权 SGD 并发布新权重版本
- `skipped`：溢出导致整步跳过，已推进到下一步

错误：`409 stale_step` / `409 future_step` / `409 frozen_shard` /
`409 invalid_token` / `422 missing_token` / `422` 各类参数与数值校验错误。

### `GET /status`

训练端查询当前步进度、**本步可训练的分片与上报标记**，以及上一步结果：

```json
{
  "current_step": 1,
  "received_shards": 3,
  "expected_shards": 4,
  "overflow_cards": [],
  "weights_version": 1,
  "num_cards": 4,
  "num_shards": 2,
  "freezing_enabled": true,
  "frozen_shards": [1],
  "trainable_shards": [0],
  "shard_tokens": { "0": "9f3c1a7e2b4d5086" },
  "reports": [ { "shard_id": 0, "token": "9f3c1a7e2b4d5086" } ],
  "shards": [
    { "shard_id": 0, "trainable": true, "frozen": false, "token": "9f3c1a7e2b4d5086" },
    { "shard_id": 1, "trainable": false, "frozen": true, "token": null }
  ],
  "last_result": {
    "step": 0,
    "skipped": false,
    "num_cards": 4,
    "total_samples": 512,
    "old_version": 0,
    "new_version": 1
  }
}
```

- `trainable_shards`：本步可训练（需要上报）的分片；`frozen_shards` 为其余分片。
- `shard_tokens`：可训练分片 → 报告标记；别名 `tokens` / `report_tokens` / `markers`。
- `reports`：同样的信息以列表形式给出，便于逐条遍历。
- `expected_shards` 只计可训练分片：`num_cards × trainable_shards`。
- 未启用冻结时 `freezing_enabled=false`、`frozen_shards=[]`，上报无需标记。

跳过步的 `last_result.skipped` 为 `true`，其余可空字段为 `null`。

### `POST /freeze`

负责人按当前步修改冻结名单（别名：`/shards/freeze`、`/frozen-shards`、
`/config/frozen-shards`，也接受 `PUT /freeze`）：

```json
{ "step": 3, "frozen_shards": [1] }
```

- `step` 必须等于服务器当前步；不符返回 `409 step_mismatch`。
- `frozen_shards` 是**完整的新名单**（替换语义），未列出的分片变为可训练；
  空列表表示全部可训练。字段别名 `shards` / `frozen` / `shard_ids` 亦可。
- 试图冻结全部分片返回 `409 all_shards_frozen`。
- 以上任何拒绝都不改动本步进度（缓冲、标记、步号、冻结名单均保持原样）。
- 成功后名单立即生效并跨步沿用，直到下一次修改。
- 新冻结的分片立即丢弃已收梯度；解冻的分片获得新标记、缓冲从空开始；
  状态未变化的分片保留其梯度与标记。
- 若修改后剩余可训练分片已收齐各卡梯度，本次请求直接发布新权重版本，
  响应 `status="updated"` 且 `published=true`；否则 `status="applied"`。

### `GET /weights`

返回请求开始时最新的**整版**权重（JSON 数组 + 版本号）。响应载荷是独立拷贝，
下载进行中发布的下一次更新不会改变本响应，也不会被下载阻塞。

### `GET /weights.npy`

同样的快照语义，返回 NumPy `.npy` 二进制，版本号在响应头 `X-Weights-Version`。

### `GET /health`

存活探针，附带当前步与版本摘要。

## 测试

```bash
pip install pytest httpx
python3 -m pytest tests/ -v
```

覆盖：完整加权更新、乱序、重传幂等/first-wins、并发重传、溢出全卡跳过、
溢出通知竞态、迟到旧步无效、未来步拒绝、参数校验、权重快照隔离、npy 下载、
配置加载与校验；分层微调（冻结开关、初始冻结名单、标记校验、冻结丢弃梯度、
始终可训练分片保留梯度与标记、解冻轮换标记、冻结时补齐即发布、步号不符与
冻结全部分片拒绝且保留进度、冻结名单跨步沿用、溢出与冻结共存）。

## 目录结构

```
app/
  config.py       本地配置加载与校验（含分片冻结配置）
  schemas.py      请求模型（上报、冻结名单）
  aggregator.py   聚合核心（内存状态、加权 SGD、溢出/跳步、分片冻结与标记）
  main.py         FastAPI 路由与异常处理
config/task.json  单任务配置
tests/            pytest 测试
Dockerfile
docker-compose.yml
```
