"""Run from repository root with Python 3.11 and Gymnasium 1.0.0."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import gymnasium as gym

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
ALPHA, GAMMA = 0.5, 0.9
SEED, EVAL_SEED = 42, 2026
NAMES = ["left", "down", "right", "up"]


def save(name, columns, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def update(q, s, a, r, ns, terminal):
    old = q[s, a]
    target = r if terminal else r + GAMMA * q[ns].max()
    q[s, a] = old + ALPHA * (target - old)
    return old, target, q[s, a]


def corridor_step(s, a):
    ns = s + (1 if a else -1)
    return ns, {0: 2, 5: 8}.get(ns, 0), ns in (0, 5)


def corridor():
    q = np.zeros((6, 2))
    rows = []
    for ep in (1, 2):
        s = 1
        while True:
            ns, r, terminal = corridor_step(s, 1)
            rows.append([ep, s, "right", ns, r, *update(q, s, 1, r, ns, terminal)])
            if terminal:
                break
            s = ns
    np.testing.assert_allclose([row[-1] for row in rows], [0,0,0,4,0,0,1.8,6])
    save("corridor.csv", "episode state action next reward old target new", rows)


def lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def choose(q, s, rng, epsilon):
    if epsilon and rng.random() < epsilon:
        return int(rng.integers(4))
    return int(rng.choice(np.flatnonzero(q[s] == q[s].max())))


def evaluate(q):
    # Independent evaluation cannot change the training RNG or the learned table.
    rng = np.random.default_rng(EVAL_SEED)
    env = lake()
    wins = 0
    for i in range(100):
        s, _ = env.reset(seed=EVAL_SEED + i)
        route = [s]
        while True:
            a = int(rng.integers(4)) if q is None else choose(q, s, rng, 0)
            s, r, terminal, timeout, _ = env.step(a)
            route.append(s)
            if terminal or timeout:
                wins += int(r)
                break
        if i == 0:
            first = route
    env.close()
    return wins, first


def train():
    env = lake()
    q = np.zeros((16, 4))
    rng = np.random.default_rng(SEED)
    scores = [[0, None, evaluate(None)[0]]]
    wins, examples = [], []
    for ep in range(1, 1001):
        s, _ = env.reset(seed=SEED + ep)
        for step in range(1, 101):
            a = choose(q, s, rng, 0.4)
            ns, r, terminal, timeout, _ = env.step(a)
            old, target, new = update(q, s, a, r, ns, terminal)
            if not examples and r == 0 and new > old:
                examples.append([ep, step, s, NAMES[a], ns, r, old, target, new])
            s = ns
            if terminal or timeout:
                wins.append(int(r))
                break
        if ep in (100, 500, 1000):
            count, route = evaluate(q)
            scores.append([ep, sum(wins[-100:]), count])
    env.close()
    assert len(wins) == 1000 and examples
    save("scores.csv", "episodes last100_train eval100", scores)
    save("episodes.csv", "episode success", enumerate(wins, 1))
    save("zero_reward.csv", "episode step state action next reward old target new", examples)
    save("q.csv", "state left down right up", ([s, *row] for s, row in enumerate(q)))
    save("route.csv", "step state", enumerate(route))
    print(scores, route, examples, "first win", wins.index(1)+1)
    plot(scores, route, examples[0])


def plot(scores, route, sample):
    fig, (ax, board) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.4, 1])
    x = np.arange(4)
    for off, idx, label, color in [(0.19, 2, "Evaluation", "#087f79"),
                                   (-0.19, 1, "Training (last 100)", "#e39942")]:
        bars = ax.bar([i+off for i in x if scores[i][idx] is not None],
                      [row[idx] for row in scores if row[idx] is not None],
                      width=.36, color=color, label=label)
        ax.bar_label(bars, padding=3)
    ax.set(xticks=x, xticklabels=["Random","100","500","1,000"], ylim=(0,120),
           ylabel="Successes per 100 games", xlabel="Episodes trained")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top","right"]].set_visible(False)
    for s in range(16):
        y, x0 = divmod(s, 4)
        hole = s in (5,7,11,12)
        color = "#273952" if hole else "#f7ce86" if s == 15 else "#dcefeb"
        board.add_patch(Rectangle((x0,y),1,1,fc=color,ec="white",lw=2))
        board.text(x0+.09,y+.22,str(s),color="white" if hole else "#273952")
        if hole:
            board.text(x0+.5,y+.6,"hole",ha="center",color="white")
    for a,b in zip(route,route[1:]):
        board.annotate("", (b%4+.5,b//4+.5), (a%4+.5,a//4+.5),
                       arrowprops=dict(arrowstyle="-|>",lw=2.5,color="#09786c"))
    board.set(xlim=(0,4),ylim=(4,0),aspect="equal",title="First final evaluation game")
    board.axis("off")
    ep, step, s, a, ns, _, old, target, new = sample
    fig.suptitle("FrozenLake    /    Q-learning without slipping", fontsize=16)
    fig.text(.06,.04,f"Seeds {SEED} / {EVAL_SEED}     Episode {ep}, step {step}     {s} -> {ns} ({a})     reward 0     old {old:g}     target {target:g}     new {new:g}")
    fig.tight_layout(rect=(0,.09,1,.95))
    fig.savefig(OUT/"lake.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    corridor()
    train()
