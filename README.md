# 本地单 GPU 在线多任务 TD-MPC2

本目录包含共享策略和世界模型、64 个训练环境的有序任务 ID、MuJoCo 模型资源、原生 episode 封装，以及单机采样和训练入口。从随机权重开始，每轮都从 64 个模拟器收集新的经验。任务通过 ID 对应到独立的 embedding。

## 在目标电脑启动

使用 Linux 或启用 NVIDIA GPU 的 WSL2、Python 3.10、Git 和可工作的 NVIDIA 驱动。首次安装 Python 依赖需要联网。在解压目录运行下面三条命令，每行等上一条成功后再继续。setup.sh 使用当前目录的 .venv。

```bash
bash setup.sh
.venv/bin/python train_online.py --config-name=smoke
.venv/bin/python train_online.py
```

短跑会用真实的 64 个模拟器在线采样，执行批量 MPC 和 GPU 梯度更新，检查 64 行任务 embedding 的梯度以及无效动作维度的掩码，最后打印 `PASS`。正式运行从独立的随机初始化开始。Windows 用户在 WSL2 内执行以上命令。如果 Python 3.10 在其他位置，可以用 `PYTHON_BIN=/path/to/python3.10 bash setup.sh`。默认安装 PyTorch 2.8.0 的 CUDA 12.8 wheel。若驱动适配 CUDA 12.6，可以用 `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash setup.sh`。Linux 需要系统提供 EGL/OpenGL 运行库。

## 采样与计算预算

每个训练任务有一个独立模拟器。每一轮先在同一张 GPU 上按组规划动作，再由 CPU 线程池并行执行各任务的 step。环境提前终止时单独 reset。GPU 规划为每个任务保留独立的候选轨迹、精英选择和热启动状态。Replay 存在主机内存，只从同一任务、同一个 episode 内抽取连续序列，超时和自然终止分别处理。默认 batch 为 128，每项恰好贡献两个序列。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| workers | 8 | 同时推进环境的 CPU 线程数，总环境数始终为 64 |
| planner_tasks_per_batch | 4 | GPU 同时规划的任务数，显存紧张时可降至 1 或 2 |
| steps | 20000 | 每个任务采样的步数，合计 128 万次训练环境交互 |
| random_rounds | 500 | 每个任务起始的随机探索步数，所有任务都有完整学习窗口后开始更新 |
| updates_per_round | 1 | 预热后，每收集 64 个 transition 的梯度更新数 |
| replay_per_task | 4096 | 每个任务的滚动 replay 容量，存于 CPU 内存 |
| eval_freq / checkpoint_freq | 5000 / 1000 | 两次评测或保存之间的轮数 |

以上是本地首轮实验的可调预算。可以直接覆盖，例如：

```bash
.venv/bin/python train_online.py workers=4 planner_tasks_per_batch=2 steps=50000 exp_name=online64_50k
```

## 结果和续跑

默认目录为 `logs/bisk_myo_dog64/1/online64/`。`model.pt` 包含可用于 adaptation 的模型和任务顺序。`training_state.pt` 包含优化器、模型、replay、计数及随机数状态。`train.csv` 记录采样和更新次数，`episodes.csv` 记录训练回报，`eval.csv` 记录独立环境上逐任务的评测回报。不同任务的奖励尺度不同，应分别读每个任务的曲线。

使用相同的实验名、种子和模型配置从最近一次完整保存处继续，可提高 steps 以延长运行。

```bash
.venv/bin/python train_online.py resume=true
```

续跑的新 CSV 单独写入以恢复轮数和时间命名的 session_from_* 子目录。接曲线时沿用旧日志至恢复轮数，随后使用新日志。续跑恢复已收集的全部 replay，64 个模拟器从新 episode 开始，采样窗口不会跨越重启边界。离开终端前可在本机 tmux 中运行长任务。训练和日志都保存在本机。

## 划分与独立环境检验

`split.csv` 列出 64 个训练任务、14 个已定 adaptation 环境和 2 个预留名额。预训练含 Bisk Humanoid / Walker 各 10 个，DMC Humanoid 2 个、Dog 4 个，以及 MyoHand 22 个、MyoFinger 11 个、MyoElbow 5 个。MotorFinger 和 MyoElbow Exo 各留一个待选名额。状态和动作统一填充为 232 / 39。训练入口只实例化 64 个训练任务，周期评测也只使用这些任务。

可单独执行原生 episode 检查，覆盖 64 个训练环境、14 个已定评测环境和两个待选组中的 10 个候选。此命令只执行环境验证。

```bash
MUJOCO_GL=egl .venv/bin/python verify_bisk_myohand34.py --config-name=config_bisk_myo_dog64
```

Bisk 2.0、MyoSuite 2.5.0 和本实验使用的 MyoSim 模型已随包提供。运行依赖采用本项目验证的 dm-control 1.0.34 和 MuJoCo 3.3.6。源码许可见 LICENSE、licenses/ 和 myosuite/simhive/myo_sim/LICENSE。[PyTorch 版本与 CUDA 安装源](https://pytorch.org/get-started/previous-versions/)
