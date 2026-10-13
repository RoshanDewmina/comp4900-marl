"""Phase 0 smoke test: step VMAS balance with random actions and time it."""

import time

import torch
import vmas


def time_balance(device: str, num_envs: int, steps: int = 100) -> None:
    env = vmas.make_env(
        scenario="balance",
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        max_steps=100,
        seed=0,
        n_agents=4,
    )
    obs = env.reset()
    print(f"[{device}] n_agents={env.n_agents} obs_dim={obs[0].shape[-1]} action_space={env.action_space[0]}")
    for _ in range(5):
        env.step([env.get_random_action(agent) for agent in env.agents])
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    total_reward = torch.zeros(num_envs, device=device)
    for _ in range(steps):
        obs, rews, dones, infos = env.step([env.get_random_action(agent) for agent in env.agents])
        total_reward += rews[0]
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(
        f"[{device}] num_envs={num_envs}: {steps} steps in {elapsed:.2f}s -> "
        f"{steps * num_envs / elapsed:,.0f} env-steps/s; mean random-policy reward sum={total_reward.mean():.2f}"
    )


if __name__ == "__main__":
    time_balance("cuda", 600)
    time_balance("cpu", 600)
