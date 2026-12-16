# 五子棋研究室

中文网页支持同屏双人、人机对弈和 AI 对弈。五子棋规则、内置 AI 和训练环境共用 Python 实现，运行时只需 Python 3.10+ 和 NumPy。

## 启动网页

在项目目录安装依赖并启动网页。

```sh
python -m pip install -e .
python -m gomoku play
```

打开 [本地棋盘](http://127.0.0.1:3000)。默认 15×15，黑先，横、竖、斜连续五子或更多即获胜。人机模式可选执黑或执白，AI 对弈可单步运行或自动播放。

双人和人机对局每走一步都会写入 `data/games.sqlite3`。两种模式都会记录双方的落子及其来源。重新开局会保留已有棋谱。用 `play --db 路径` 可指定数据库位置。

## 导出人类对局与自博弈数据

```sh
python -m gomoku export-games --out data/human.npz
python -m gomoku selfplay --envs 8 --workers 2 --episodes 32 --policy heuristic --seed 42 --out data/selfplay.npz
```

两个命令生成同一种 NumPy 数据格式。要一起保存中途结束的棋局，在导出命令加上 `--include-incomplete`。使用了其他数据库位置时，导出命令也需要传入相同的 `--db`。

每条样本都记录**落子前**的状态。表中 `T` 为落子总数，`N` 为棋盘边长，`E` 为对局数。

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `observations` | `[T, 2, N, N]` | 当前执棋方、对手各一张二值棋盘 |
| `action_masks` | `[T, N²]` | 落子前每个交叉点是否合法 |
| `actions` | `[T]` | 动作编号 `row * N + col`，行列从 0 开始 |
| `actors` | `[T]` | 落子方，黑 `1`，白 `-1` |
| `controllers` / `policy_names` | 各 `[T]` | 落子来源 `human` 或 `ai`，及 AI 策略名称 |
| `rewards` / `terminated` | 各 `[T]` | 即时奖励与该动作是否结束棋局 |
| `value_targets` / `outcome_valid` | 各 `[T]` | 落子方视角的胜 `+1`、负 `-1`、和 `0`，及该标签是否有效 |
| `episode_offsets` / `episode_ids` | `[E+1]` / `[E]` | 第 `i` 局的数据区间为 `offsets[i]:offsets[i+1]`，另存棋局 ID |

未结束棋局的 `outcome_valid` 为假，`value_targets` 的零值是占位值。做模仿学习时可用棋手来源筛选动作，做价值学习时用终局标签掩码筛选。

```python
import numpy as np

with np.load("data/human.npz", allow_pickle=False) as data:
    human = data["controllers"] == "human"
    inputs = data["observations"][human]
    legal_actions = data["action_masks"][human]
    demonstrated_actions = data["actions"][human]
    labeled = data["outcome_valid"]
    outcome_targets = data["value_targets"][labeled]
```

## 接入自己的策略

`GomokuEnv` 提供 `reset()`、`observe()` 和 `step(action)`。棋盘为当前执棋方视角，终局后合法动作掩码全为假。每走一步都会把视角交给另一方。环境的即时奖励是获胜落子 `+1`，其余为 `0`。在同一个当前玩家价值函数上做一步自举时，对手视角的下一状态价值要取反，终局直接使用即时奖励。

`BatchGomokuEnv` 提供对应的批量操作。省略 `indices` 时处理整批，传入索引时返回该顺序的紧凑批次。可重置已结束的槽位，同时保留其他棋局。每个策略调用接收 `[B, 2, N, N]` 的棋盘、`[B, N²]` 的掩码和每局的 NumPy 随机数生成器，返回形状为 `[B]` 的整数合法动作。

```python
from gomoku import BatchGomokuEnv, collect_self_play, save_dataset
import numpy as np


def my_policy(batch, rngs):
    # 把这里替换为一次模型批量推理。采样前用 action_mask 屏蔽非法动作。
    return np.array([
        rng.choice(np.flatnonzero(mask))
        for mask, rng in zip(batch.action_mask, rngs)
    ], dtype=np.int64)


if __name__ == "__main__":
    with BatchGomokuEnv(num_envs=8, size=15, workers=2) as env:
        games = collect_self_play(env, my_policy, episodes=32, seed=42, policy_name="my-policy")
    save_dataset("data/custom.npz", games, size=15)
```

`workers=0` 在一个进程中运行，正数将棋局推进分配到常驻子进程。策略推理一直在主进程运行。多进程使用 `spawn`，请将示例保存为脚本运行并保留 `if __name__ == "__main__"`。固定种子会为每局生成独立的随机数流。内置的 `random_policy` 和 `heuristic_policy` 使用同一个接口。

## 运行测试

```sh
python -m unittest discover -s tests -v
```
