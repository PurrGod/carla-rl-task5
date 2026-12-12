#!/usr/bin/env python3
"""REINFORCE with a value baseline, written from scratch, on CarRacing-v3.

This is a *complete RL algorithm implemented by hand*. The only imports are:
  * gymnasium   - the environment API (env.reset / env.step)   -> allowed
  * torch       - neural nets + optimizer (a DL library)        -> allowed
  * numpy / matplotlib - bookkeeping + the plot                 -> allowed
There is NO `import stable_baselines3` anywhere. The learning math below is
the algorithm; nothing else is doing it for us.

Algorithm (vanilla policy gradient / REINFORCE, plus a baseline):
  1. Play one episode with the current policy pi(a|s), recording
       log pi(a_t|s_t), V(s_t), reward r_t and entropy.
  2. Compute the discounted return G_t = r_t + gamma*r_{t+1} + ...   (Monte Carlo)
  3. Advantage  A_t = G_t - V(s_t)        <- the value net is the baseline;
                                             subtracting it cuts variance.
  4. Losses:
       policy : -E[ log pi(a_t|s_t) * A_t ]   (push up good actions)
       value  :  E[ (V(s_t) - G_t)^2 ]        (fit the baseline)
       entropy: -E[ H(pi) ]                   (small bonus to keep exploring)
  5. One gradient step. Repeat.

Then plot the per-episode return over time. That plot is the deliverable.

Run:  python reinforce_carracing.py --episodes 400
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

import gymnasium as gym  # env API only


# --------------------------------------------------------------------------
# Network: a small CNN shared by the policy head and the value head.
# --------------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, n_actions: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=4), nn.ReLU(),   # 96x96 -> 23x23
            nn.Conv2d(16, 32, kernel_size=4, stride=2), nn.ReLU(),  # 23x23 -> 10x10
            nn.Flatten(),
        )
        with torch.no_grad():  # figure out the flattened size the easy way
            n_flat = self.cnn(torch.zeros(1, 3, 96, 96)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU())
        self.pi_head = nn.Linear(128, n_actions)  # action logits
        self.v_head = nn.Linear(128, 1)           # state value

    def forward(self, x):
        h = self.fc(self.cnn(x))
        return self.pi_head(h), self.v_head(h).squeeze(-1)


def preprocess(obs: np.ndarray, device) -> torch.Tensor:
    """(H, W, 3) uint8 in [0,255] -> (1, 3, H, W) float in [0,1]."""
    x = torch.as_tensor(obs, dtype=torch.float32, device=device)
    return (x.permute(2, 0, 1) / 255.0).unsqueeze(0)


def train(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Discrete(5) keeps the action distribution a simple Categorical.
    env = gym.make("CarRacing-v3", continuous=False)
    n_actions = env.action_space.n

    net = ActorCritic(n_actions).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    os.makedirs(args.logdir, exist_ok=True)
    csv_path = os.path.join(args.logdir, "episode_returns.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["episode", "return", "steps"])

    returns_history = []
    total_steps = 0
    start = time.time()

    for episode in range(1, args.episodes + 1):
        obs, _ = env.reset()
        log_probs, values, rewards, entropies = [], [], [], []

        for _ in range(args.max_steps):
            logits, value = net(preprocess(obs, device))
            dist = Categorical(logits=logits)      # pi(a|s)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            values.append(value.squeeze(0))
            entropies.append(dist.entropy())

            obs, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(float(reward))
            total_steps += 1
            if terminated or truncated:
                break

        # ---- discounted returns, computed backwards ----
        discounted, running = [], 0.0
        for r in reversed(rewards):
            running = r + args.gamma * running
            discounted.append(running)
        discounted.reverse()

        returns = torch.tensor(discounted, dtype=torch.float32, device=device)
        log_probs = torch.stack(log_probs)
        values = torch.stack(values)
        entropy = torch.stack(entropies).mean()

        # ---- advantages (use the value net as a baseline) ----
        with torch.no_grad():
            adv = returns - values
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalise -> stable step

        policy_loss = -(log_probs * adv).mean()
        value_loss = ((returns - values) ** 2).mean()
        loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

        ep_return = float(sum(rewards))
        returns_history.append(ep_return)
        writer.writerow([episode, ep_return, len(rewards)])

        if episode % args.log_every == 0:
            avg = np.mean(returns_history[-args.log_every:])
            print(f"episode {episode:5d} | steps {total_steps:7d} | "
                  f"avg return (last {args.log_every}) {avg:8.2f} | "
                  f"elapsed {time.time() - start:6.1f}s", flush=True)

    csv_file.close()
    torch.save(net.state_dict(), os.path.join(args.logdir, "reinforce_policy.pt"))

    # ---- the deliverable plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rolling(x, w):
        if len(x) < w:
            return list(range(1, len(x) + 1)), x
        y = np.convolve(x, np.ones(w) / w, mode="valid")
        return list(range(w, len(x) + 1)), list(y)

    xs, ys = rolling(returns_history, args.smooth)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(returns_history) + 1), returns_history,
            alpha=0.3, label="episode return")
    ax.plot(xs, ys, linewidth=2, label=f"{args.smooth}-episode moving average")
    ax.set_xlabel("episode")
    ax.set_ylabel("return")
    ax.set_title("CarRacing-v3 - REINFORCE with value baseline (from scratch)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(args.logdir, "reinforce_reward.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--smooth", type=int, default=20)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--logdir", default="reinforce_logs/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
