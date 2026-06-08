# 个性化学习 Web Demo

这是独立于训练脚本的网页 Demo。当前运行链路使用：

- `checkpoints/best_proactive_questioner` 生成澄清问题；
- `models/Qwen2.5-72B-Instruct` 负责强 Planner 判断、信息是否足够判断，以及最终方案生成；
- `learning_web/` 保存产品 Demo 代码，不和 `docs/training/` / PPO-RFT 训练脚本混在一起。

## CPU Mock Smoke

```bash
python3 -m learning_web.app --mock --host 127.0.0.1 --port 8080
```

打开：

```text
http://127.0.0.1:8080
```

## GPU 真实模型启动

推荐使用带 Planner 的独立启动脚本。它不会替换 `scripts/run_current_gpu_job.sh`，也不会停止或重启 `keep_gpu.py`：

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

默认监听：

```text
127.0.0.1:8081
```

在你的个人电脑上建立 SSH tunnel：

```bash
ssh -L 18081:127.0.0.1:8081 root@183.242.150.6 -p 32259
```

然后浏览器打开：

```text
http://127.0.0.1:18081
```

也可以手动指定端口：

```bash
PORT=8082 bash learning_web/run_gpu_web_demo_with_planner.sh
```

对应 tunnel 改成：

```bash
ssh -L 18082:127.0.0.1:8082 root@183.242.150.6 -p 32259
```

## 运行方式说明

`run_gpu_web_demo_with_planner.sh` 只启动一个 FastAPI 后端进程。后端加载提问模型和 `Qwen2.5-72B-Instruct`，并通过 `--planner-use-answer-model` 复用同一个强模型实例做 Planner，不再启动外部 planner 服务，也不再依赖 vLLM。

保留的基础脚本：

```bash
bash learning_web/run_gpu_web_demo.sh
```

这个脚本不启用强 Planner，只保留早期的基础问答/最终方案流程，主要用于对照或排查。

## 测试

```bash
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v
```
