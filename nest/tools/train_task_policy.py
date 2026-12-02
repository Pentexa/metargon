"""Fit the shared Transformer's task output from Academy training episodes."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from academy.envs.gridworld import ACTIONS, MechanismGrid
from academy.envs.tasks import get_splits, make_episodes
from nest.agent_session import NestSession
from nest.local_brain import (
    LocalBrain, configure_cpu_threads, save_checkpoint, tokenizer_from_state,
)
from nest.storage import NestStorage
from nest.task_policy import action_tokens


def rollouts(pool, split, seeds, root, policy=None):
    samples = []
    solved = 0
    for seed in seeds:
        spec, = make_episodes(pool, split, seed, episodes=1)
        env = MechanismGrid(spec.config, spec.max_steps, spec.noise_q)
        obs = env.reset(spec.spec_seed)
        agent = NestSession(storage=NestStorage(root)).agent
        agent.episode_start(spec, env.geom)

        def choose(observation, geometry, options, suggestion):
            if policy is not None:
                return policy(observation, geometry, options, suggestion)
            action = suggestion or agent.rng.choice(options)
            samples.append((observation, geometry, options, suggestion, action))
            return action

        while not env.finished and env.steps < env.max_steps:
            action = agent.act(obs, choose_action=choose)
            if action is None:
                break
            result = env.step(action)
            agent.learn(obs, action, result)
            obs = result.observation
        solved += int(env.finished)
    return samples, solved


def features(brain, tokenizer, samples, device, hint_dropout=0.0):
    rng = random.Random(709)
    rows, targets, legal = [], [], []
    for obs, geom, options, suggestion, action in samples:
        if rng.random() < hint_dropout:
            suggestion = None
        rows.append(action_tokens(tokenizer, brain.config.context,
                                  obs, geom, options, suggestion))
        targets.append(ACTIONS.index(action))
        legal.append([name in options for name in ACTIONS])
    states = []
    with torch.no_grad():
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            width = max(map(len, batch))
            ids = torch.tensor([row + [0] * (width - len(row)) for row in batch],
                               device=device)
            ends = torch.tensor([len(row) - 1 for row in batch], device=device)
            states.append(brain.hidden_states(ids)[torch.arange(len(batch), device=device), ends])
    return (torch.cat(states), torch.tensor(targets, device=device),
            torch.tensor(legal, device=device))


def fit(checkpoint, output):
    configure_cpu_threads()
    torch.manual_seed(709)
    device = torch.device("cpu")
    source, _, payload = LocalBrain.from_checkpoint(checkpoint, device=str(device))
    tokenizer = tokenizer_from_state(payload.get("tokenizer"))
    config = replace(source.config, task_action_count=len(ACTIONS))
    if source.config.task_action_count:
        raise ValueError("input checkpoint already has a task policy")
    brain = LocalBrain(config).to(device).eval()
    missing, extra = brain.load_state_dict(source.state_dict(), strict=False)
    if set(missing) != {"task_output.weight", "task_output.bias"} or extra:
        raise ValueError("could not preserve the original model weights")

    pools = get_splits()
    validation_seeds = range(7100, 7112)
    with TemporaryDirectory(prefix="metargon-task-") as directory:
        root = Path(directory)
        train, _ = rollouts(pools["train"], "train", range(7000, 7040), root)
        validation, baseline_solved = rollouts(pools["val"], "val", validation_seeds, root)
        x, y, mask = features(brain, tokenizer, train, device, hint_dropout=0.1)
        xv, yv, validation_mask = features(brain, tokenizer, validation, device)
        optimizer = torch.optim.AdamW(brain.task_output.parameters(), lr=0.025)
        for _ in range(160):
            optimizer.zero_grad()
            scores = brain.task_output(x).masked_fill(~mask, -torch.inf)
            F.cross_entropy(scores, y).backward()
            optimizer.step()

        with torch.no_grad():
            predictions = brain.task_output(xv).masked_fill(~validation_mask, -torch.inf).argmax(1)
            agreement = int((predictions == yv).sum().item())

        # Exercise the production action path in closed-loop episodes before publishing.
        from nest.local_brain_client import LocalBrainClient

        candidate = root / "lora-brain.pt"
        training = dict(payload.get("training") or {})
        save_checkpoint(candidate, brain, training=training, tokenizer=tokenizer)
        client = LocalBrainClient(candidate, create_base=False)
        _, solved = rollouts(pools["val"], "val", validation_seeds, root,
                             policy=client.choose_task_action)
    metrics = {
        "train_positions": len(train), "validation_positions": len(validation),
        "validation_agreement": agreement, "validation_episodes": len(validation_seeds),
        "validation_solved": solved, "planner_validation_solved": baseline_solved,
    }
    training["task_policy"] = metrics
    save_checkpoint(output, brain, training=training, tokenizer=tokenizer)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output checkpoints must be different")
    print(json.dumps(fit(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
