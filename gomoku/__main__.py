from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from .batch import BatchGomokuEnv
from .dataset import save_dataset
from .policies import POLICIES
from .records import DEFAULT_DB, GameStore
from .selfplay import collect_self_play


def _play(args: argparse.Namespace) -> None:
    from .web import serve

    serve(args.host, args.port, args.db)


def _selfplay(args: argparse.Namespace) -> None:
    with BatchGomokuEnv(args.envs, size=args.size, workers=args.workers) as env:
        episodes = collect_self_play(
            env, POLICIES[args.policy], args.episodes, seed=args.seed, policy_name=args.policy
        )
    if args.out is not None:
        save_dataset(args.out, episodes, args.size)

    counts = {winner: sum(episode.winner == winner for episode in episodes) for winner in (1, -1, 0)}
    print(f"采样 {len(episodes)} 局 · {sum(len(episode.moves) for episode in episodes)} 手")
    print(f"黑胜 {counts[1]} · 白胜 {counts[-1]} · 和棋 {counts[0]}")
    if args.out is not None:
        print(f"训练数据已保存到 {args.out}")


def _export_games(args: argparse.Namespace) -> None:
    if not args.db.is_file():
        raise ValueError(f"找不到棋谱数据库 {args.db}")
    if args.db.resolve() == args.out.resolve() or args.out.exists() and args.db.samefile(args.out):
        raise ValueError("导出文件和棋谱数据库必须使用不同路径")

    games = GameStore(args.db).read_episodes(include_incomplete=args.include_incomplete)
    save_dataset(args.out, games, size=15)
    count = sum(len(game.moves) for game in games)
    human_moves = sum(move.controller == "human" for game in games for move in game.moves)
    print(f"已导出 {len(games)} 局 · {count} 手，其中 {human_moves} 手由人类落子")
    print(f"训练数据已保存到 {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gomoku", description="五子棋对弈与强化学习环境")
    commands = parser.add_subparsers(dest="command", required=True)

    play = commands.add_parser("play", help="启动中文对弈网页")
    play.add_argument("--host", default="127.0.0.1")
    play.add_argument("--port", type=int, default=3000)
    play.add_argument("--db", type=Path, default=DEFAULT_DB, help="棋谱数据库路径")
    play.set_defaults(run=_play)

    selfplay = commands.add_parser("selfplay", help="并行采样自博弈棋谱")
    selfplay.add_argument("--envs", type=int, default=8, help="棋局槽位数量")
    selfplay.add_argument("--workers", type=int, default=0, help="子进程数量，0 表示单进程")
    selfplay.add_argument("--size", type=int, default=15, help="棋盘边长")
    selfplay.add_argument("--episodes", type=int, default=32, help="采样完整棋局数量")
    selfplay.add_argument("--policy", choices=POLICIES, default="heuristic")
    selfplay.add_argument("--seed", type=int, help="随机种子")
    selfplay.add_argument("--out", type=Path, help="导出 NumPy .npz 文件")
    selfplay.set_defaults(run=_selfplay)

    export = commands.add_parser("export-games", help="导出含人类棋手的网页棋谱")
    export.add_argument("--db", type=Path, default=DEFAULT_DB, help="棋谱数据库路径")
    export.add_argument("--out", type=Path, required=True, help="导出 NumPy .npz 文件")
    export.add_argument("--include-incomplete", action="store_true", help="一并导出未结束棋局")
    export.set_defaults(run=_export_games)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(2, f"错误：{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
