# W&B Run 数据结构

一个标准 W&B run 的数据层级：

```
Run
├── meta          id, name, state, tags, created_at, url, job_type, group
│
├── config        训练前设置的超参数
│                 e.g. learning_rate, batch_size, architecture
│
├── summary       每个 metric 的最终值（最后一步 or define_metric 指定的 best）
│                 e.g. val_loss, train_loss, epoch
│
├── history       每个 step 的所有 metric（时间序列）
│                 通过 run.scan_history() 或 run.history() 拉取
│
└── system        系统监控，独立 stream，需 stream="events" 才能拉
                  e.g. GPU util, GPU memory, CPU%, RAM, network I/O
                  列名形如 "system/gpu.0.gpu", "system/gpu.0.memory"
```

## 各层对比

| | 来源 | 获取方式 | 粒度 |
|---|---|---|---|
| config | 用户 `wandb.init(config=...)` | `r.config` | 一次性 |
| summary | 自动取最后一步 or `summary="min"` | `r.summary` | 一次性 |
| history | 用户每步 `run.log(...)` | `run.scan_history()` | per-step |
| system | W&B agent 自动采集 | `run.scan_history(stream="events")` | per-interval |

## 模块映射

- `runs.py` — meta + config + summary，适合跨 run 比较
- `history.py` — per-step 时间序列（history）
- `viz.py` — 可视化 helpers，消费上面两者的输出
- system metrics 按需通过 `stream="events"` 拉取
