"""Live terminal demo of the Snakes & Ladders RL project.

    python demo.py                        train Q-Learning live on the 50-square board
    python demo.py --size 100             same, on another benchmark board (30, 50 or 100)
    python demo.py --seed 123             same, on a brand-new random board (pick any number)
    python demo.py compare                all 5 algorithms against the BFS shortest path
    python demo.py dice                   random dice: saved DQN / PPO / A2C models against the exact optimum

The environment and the agents are not re-implemented here: they are read from snakes_ladders_rl.ipynb,
so the demo always runs the same code as the study.
"""
import argparse
import ast
import json
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

ROOT = Path(__file__).resolve().parent
NEEDED = {"GAMMA", "REWARDS_V0", "REWARDS_V1", "transition", "shield_transition", "DiceBoardEnv", "bfs_shortest_path",
          "generate_board", "BOARD_SPECS", "BOARDS", "build_model", "value_iteration", "evaluate", "rollout",
          "random_policy", "q_policy", "TabularAgent"}


def load_project():
    """Execute only the needed definitions from the notebook and return them as a namespace."""
    ns = dict(gym=gym, spaces=spaces, np=np, pd=pd, Counter=Counter, deque=deque)
    nb = json.loads((ROOT / "snakes_ladders_rl.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            names = {node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
                {t.id for t in node.targets if isinstance(t, ast.Name)} if isinstance(node, ast.Assign) else set()
            if names & NEEDED:
                exec(compile(ast.Module([node], []), "snakes_ladders_rl.ipynb", "exec"), ns)
    missing = NEEDED - ns.keys()
    if missing:
        sys.exit(f"Not found in the notebook: {sorted(missing)}")
    return ns


P = load_project()
DiceBoardEnv, TabularAgent, evaluate, rollout = P["DiceBoardEnv"], P["TabularAgent"], P["evaluate"], P["rollout"]
EPISODES = {30: 2000, 50: 3000, 100: 5000}

# ------------------------------------------------------------------ terminal output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
os.system("")                                      # switches on ANSI colours in the Windows console
USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def paint(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def title(text):
    print("\n" + paint(f"=== {text} ===", "1;36"))


def show_board(board, visited=()):
    n, jumps = board["n"], board["jumps"]
    cols = 6 if n <= 30 else 10
    for row in reversed(range(-(-n // cols))):
        squares = [row * cols + c + 1 for c in range(cols)]
        line = ""
        for sq in squares if row % 2 == 0 else squares[::-1]:
            if sq > n:
                line += " " * 8
                continue
            cell = f"{sq}>{jumps[sq]}" if sq in jumps else str(sq)
            cell = ("*" if sq in visited else " ") + f"{cell:<7}"
            color = "1;30;43" if sq in visited else \
                "32" if jumps.get(sq, 0) > sq else "31" if sq in jumps else "90"
            line += paint(cell, color)
        print("  " + line)
    print("  " + paint("14>28 = ladder", "32") + "   " + paint("17>10 = snake", "31") + "   * = square visited")


def show_game(game):
    for pos, dice, event, dest, reward in game["trace"]:
        color = {"ladder": "32", "goal": "1;32", "snake": "31", "invalid": "33"}.get(event, "0")
        print("   " + paint(f"square {pos:>3}  dice {dice}  ->  {dest:>3}   {event:<8} reward {reward:+.0f}", color))
    result = paint("REACHED THE GOAL", "1;32") if game["success"] else paint("DID NOT REACH THE GOAL", "1;31")
    print(f"   {result} in {game['moves']} moves, total reward {game['ret']:+.0f}")


# ------------------------------------------------------------------ demos
def pick_board(size, seed):
    if seed is None:
        return f"benchmark board, {size} squares", P["BOARDS"][f"Board {size}"]
    count = {30: 3, 50: 5, 100: 8}[size]
    jumps = P["generate_board"](size, count, count, seed=seed)
    return f"NEW random board, {size} squares, seed {seed}", dict(n=size, jumps=jumps, max_steps=size // 3)


def references(board):
    """Shortest path (BFS) and the optimal policy (value iteration). The agent never sees either."""
    bfs = P["bfs_shortest_path"](board["n"], board["jumps"])[0]
    best = rollout(P["q_policy"](P["value_iteration"](DiceBoardEnv(**board))), DiceBoardEnv(**board))
    return bfs, best


def discounted(game):
    """What the agent really maximises: later rewards count a little less (gamma = 0.99)."""
    return sum(P["GAMMA"] ** t * step[-1] for t, step in enumerate(game["trace"]))


def demo_train(size, seed):
    name, board = pick_board(size, seed)
    title(f"1. The game: {name}")
    show_board(board)

    title("2. BEFORE training: the agent plays randomly")
    show_game(rollout(P["random_policy"], DiceBoardEnv(**board), seed=3))
    rnd = evaluate(P["random_policy"], DiceBoardEnv(**board), 300)
    print(f"   Over 300 random games it wins {rnd['success']:.0%}.")

    title("3. Training Q-Learning live")
    env, total = DiceBoardEnv(**board), EPISODES[size]
    agent = TabularAgent(env.n_states, env.action_space.n, "qlearning", seed=0)
    t0 = time.perf_counter()
    log = agent.train(env, total, snapshots=[0, 5, 10, 20, 50, 100, 500])
    seconds = time.perf_counter() - t0
    print("   episodes   best route found so far")
    for episodes, q in log["snapshots"].items():
        g = rollout(P["q_policy"](q), DiceBoardEnv(**board))
        status = f"{g['moves']} moves, reward {g['ret']:+.0f}" if g["success"] else "does not reach the goal yet"
        print(f"   {episodes:>8}   {status}")
    print(f"   {total} games played in {seconds:.1f} seconds.")

    title("4. AFTER training: the agent plays what it learned")
    game = rollout(agent.predict, DiceBoardEnv(**board))
    show_board(board, set(game["squares"]))
    show_game(game)

    title("5. Is it really the best?")
    bfs, best = references(board)
    print(f"   Learned route                    : {game['moves']} moves, reward {game['ret']:+.0f}, discounted {discounted(game):+.1f}")
    print(f"   Optimal policy (value iteration) : {best['moves']} moves, reward {best['ret']:+.0f}, discounted {discounted(best):+.1f}")
    print(f"   Shortest route (BFS)             : {bfs} moves")
    if not best["success"]:
        print(paint("   On this board the +20 ladder bonus can be farmed forever (reward hacking, notebook section 3.3).", "33"))
    elif game["success"] and discounted(game) > discounted(best) - 1e-6:
        print(paint("   The agent found the optimal policy.", "1;32"))
        if game["moves"] > bfs:
            print("   It is longer than the BFS route on purpose: the goal is the most reward, not the fewest moves.")
    else:
        print(paint("   It learned a winning route, but not the optimal one: it explored too little around the better route."
                    if game["success"] else "   It has not learned to finish this board yet.", "33"))


def load_model(name, algo):
    import stable_baselines3 as sb3                # imported only when needed: it takes a few seconds
    model = getattr(sb3, algo).load(ROOT / "models" / f"{name}_{algo}_seed0", device="cpu")
    return lambda env: int(model.predict(env._obs(), deterministic=True)[0])


def demo_compare(size):
    _, board = pick_board(size, None)
    title(f"All algorithms on the {size}-square board")
    show_board(board)
    bfs, best = references(board)
    print(f"\n   {'algorithm':<12}{'how':<24}{'wins':>6}{'moves':>7}{'reward':>8}")
    rnd = evaluate(P["random_policy"], DiceBoardEnv(**board), 300)
    print(f"   {'Random':<12}{'no learning':<24}{rnd['success']:>6.0%}{rnd['moves']:>7.1f}{rnd['ret']:>8.1f}")
    for label, method in (("Q-Learning", "qlearning"), ("SARSA", "sarsa")):
        env = DiceBoardEnv(**board)
        agent = TabularAgent(env.n_states, env.action_space.n, method, seed=0)
        t0 = time.perf_counter()
        agent.train(env, EPISODES[size])
        how = f"trained now in {time.perf_counter() - t0:.1f} s"
        r = evaluate(agent.predict, DiceBoardEnv(**board), 20)
        print(f"   {label:<12}{how:<24}{r['success']:>6.0%}{r['moves']:>7.1f}{r['ret']:>8.1f}")
    for algo in ("DQN", "PPO", "A2C"):
        r = evaluate(load_model(f"Board{size}", algo), DiceBoardEnv(**board), 20)
        print(f"   {algo:<12}{'saved trained model':<24}{r['success']:>6.0%}{r['moves']:>7.1f}{r['ret']:>8.1f}")
    print(paint(f"   {'BFS / VI':<12}{'exact optimum':<24}{1:>6.0%}{bfs:>7.1f}{best['ret']:>8.1f}", "1;32"))


def demo_dice():
    board = dict(P["BOARDS"]["Board 50"], random_dice=True, max_steps=200)
    title("Random dice, 50 squares: the agent sees the roll, then chooses STAY or MOVE")
    show_board(board)
    dqn = load_model("RandomDice", "DQN")
    title("One game played by the saved DQN model")
    show_game(rollout(dqn, DiceBoardEnv(**board), seed=7))
    title("500 games each")
    policies = {"Always move": lambda env: 1, "A2C": load_model("RandomDice", "A2C"),
                "PPO": load_model("RandomDice", "PPO"), "DQN": dqn,
                "Exact optimum": P["q_policy"](P["value_iteration"](DiceBoardEnv(**board)))}
    print(f"   {'policy':<16}{'reward':>8}{'moves':>8}{'snakes hit per game':>22}")
    for name, policy in policies.items():
        r = evaluate(policy, DiceBoardEnv(**board), 500, seed=77_000)
        print(f"   {name:<16}{r['ret']:>8.1f}{r['moves']:>8.1f}{r['snakes']:>22.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Live demo of the Snakes & Ladders RL project.")
    ap.add_argument("mode", nargs="?", default="train", choices=["train", "compare", "dice"])
    ap.add_argument("--size", type=int, default=50, choices=[30, 50, 100], help="board size")
    ap.add_argument("--seed", type=int, help="any number: creates a new random board (train mode)")
    args = ap.parse_args()
    if args.seed is not None and (args.mode != "train" or args.seed < 0):
        ap.error("--seed needs a number >= 0 and works only in train mode")
    {"train": lambda: demo_train(args.size, args.seed), "compare": lambda: demo_compare(args.size),
     "dice": demo_dice}[args.mode]()
    print()
