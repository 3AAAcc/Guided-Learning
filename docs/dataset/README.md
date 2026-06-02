# Dataset Docs

The base dataset is complete and validated.

- `schema.md`: record schema, task types, fields, distribution, and split expectations.
- `pipeline.md`: notes on deriving RL/proactive-information-gathering environments and evaluation artifacts from `data/tasks.jsonl`.

Main dataset:

```text
data/tasks.jsonl
```

Current split files for PPO/RFT experiments:

```text
data/ppo_train.jsonl
data/ppo_dev.jsonl
data/ppo_test.jsonl
```
