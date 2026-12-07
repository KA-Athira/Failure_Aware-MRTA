#!/usr/bin/env python3
"""
Evaluate a trained checkpoint from:
mrta_fully_decentralized_graphtransformer_mappo_patched.py

Writes:
1. per-instance CSV
2. summary CSV

Also saves:
- ok : 1 if the instance completed fully, else 0

Example:
python3 evaluate_mrta_local_graph.py \
    --data_dir ./problem_instances/constraints \
    --solution_dir ./problem_instances/solutions \
    --checkpoint runs/decentralized_mrta_local_graph/decentralized_mrta_local_graph_mappo.pt \
    --train_script ./mrta_fully_decentralized_graphtransformer_mappo_patched.py \
    --device cuda \
    --max_instances 1000 \
    --map_width 16 \
    --failure_prob 0.10 \
    --permanent_failure_prob 0.15 \
    --recovery_delay 5.0 \
    --restart_penalty 0.25 \
    --failure_reward_penalty 1.5 \
    --max_failures_per_episode 2 \
    --min_progress_frac 0.20 \
    --max_progress_frac 0.80 \
    --max_invalid_actions 10 \
    --downtime_blocks_selection \
    --collision_penalty 0.3 \
    --idle_penalty 0.05 \
    --task_completion_reward 4.0 \
    --partial_progress_reward 2.0 \
    --deadlock_penalty 2.5 \
    --save_csv eval_results.csv \
    --save_summary_csv eval_summary.csv
"""

import os
import csv
import random
import argparse
import importlib.util
from typing import Dict, Any, List

import numpy as np
import torch


def load_training_module(script_path: str):
    spec = importlib.util.spec_from_file_location("mrta_train_mod", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def greedy_action(model, gs, device):
    with torch.no_grad():
        out = model.forward(gs, device)
        logits = out["logits"]
        action = int(torch.argmax(logits).item())
    return action


def evaluate_one_instance(
    mod,
    model,
    inst,
    device_t,
    args,
    ckpt_cfg,
) -> Dict[str, Any]:
    env = mod.DecentralizedMRTAEnv(
        inst,
        map_width=args.map_width,
        task_view_radius=ckpt_cfg["task_view_radius"],
        robot_comm_radius=ckpt_cfg["robot_comm_radius"],
        max_candidate_tasks=ckpt_cfg["max_candidate_tasks"],
        failure_prob=args.failure_prob,
        permanent_failure_prob=args.permanent_failure_prob,
        recovery_delay=args.recovery_delay,
        restart_penalty=args.restart_penalty,
        failure_reward_penalty=args.failure_reward_penalty,
        max_failures_per_episode=args.max_failures_per_episode,
        min_progress_frac=args.min_progress_frac,
        max_progress_frac=args.max_progress_frac,
        max_invalid_actions=args.max_invalid_actions,
        downtime_blocks_selection=args.downtime_blocks_selection,
        lap_k=ckpt_cfg["lap_k"],
        collision_penalty=args.collision_penalty,
        idle_penalty=args.idle_penalty,
        task_completion_reward=args.task_completion_reward,
        partial_progress_reward=args.partial_progress_reward,
        deadlock_penalty=args.deadlock_penalty,
    )

    states = env.reset()
    done = False
    steps = 0
    max_steps = 4 * inst.num_tasks + 8
    total_reward = 0.0

    collisions = 0
    contentions = 0
    invalids = 0
    failures = 0

    while not done and steps < max_steps:
        joint_actions = {}
        for r in range(inst.num_robots):
            joint_actions[r] = greedy_action(model, states[r], device_t)

        next_states, reward_dict, done, info = env.step(joint_actions)

        total_reward += float(sum(reward_dict.values()))
        collisions += int(info.get("collisions", 0))
        contentions += int(info.get("contentions", 0))
        invalids += int(info.get("invalids", 0))
        failures += int(info.get("failures", 0))

        states = next_states
        steps += 1

    completed_all = len(env._scheduled_set) == inst.num_tasks
    ok = 1 if completed_all else 0
    deadlock = (not completed_all) and done
    timed_out = (not done and steps >= max_steps)

    permanent_failed_robots = int(np.sum(env.failed_robot_permanent))
    temp_unavailable_robots = int(
        np.sum([1 for r in range(inst.num_robots) if env._robot_temp_unavail(r)])
    )
    interrupted_tasks = int(np.sum(env.task_interruptions > 0))
    total_interruptions = int(np.sum(env.task_interruptions))

    ddl_violations = 0.0
    for t, finish in env.task_finish_times.items():
        ddl_violations += float(env._ddl_violation(t, finish))

    return {
        "instance": inst.base_name,
        "ok": int(ok),
        "num_tasks": int(inst.num_tasks),
        "num_robots": int(inst.num_robots),
        "reward": float(total_reward),
        "steps": int(steps),
        "completed_all": bool(completed_all),
        "deadlock": bool(deadlock),
        "timed_out": bool(timed_out),
        "makespan": float(env.final_makespan()),
        "balance": float(env.final_balance()),
        "invalid_action_rate": float(env.invalid_action_rate()),
        "failure_rate": float(env.failure_rate()),
        "deadline_violation_sum": float(ddl_violations),
        "tasks_completed": int(len(env._scheduled_set)),
        "completion_ratio": float(len(env._scheduled_set) / max(inst.num_tasks, 1)),
        "collisions": int(collisions),
        "contentions": int(contentions),
        "invalids": int(invalids),
        "failures": int(failures),
        "permanent_failed_robots": int(permanent_failed_robots),
        "temp_unavailable_robots_end": int(temp_unavailable_robots),
        "interrupted_tasks": int(interrupted_tasks),
        "total_interruptions": int(total_interruptions),
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {}

    def mean(key):
        return float(np.mean([r[key] for r in results]))

    def summ(key):
        return float(np.sum([r[key] for r in results]))

    return {
        "instances_evaluated": len(results),
        "avg_reward": mean("reward"),
        "avg_steps": mean("steps"),
        "avg_makespan": mean("makespan"),
        "avg_balance": mean("balance"),
        "avg_invalid_action_rate": mean("invalid_action_rate"),
        "avg_failure_rate": mean("failure_rate"),
        "avg_deadline_violation_sum": mean("deadline_violation_sum"),
        "avg_completion_ratio": mean("completion_ratio"),
        "success_rate": mean("completed_all"),
        "success_rate_ok": mean("ok"),
        "deadlock_rate": mean("deadlock"),
        "timeout_rate": mean("timed_out"),
        "avg_collisions": mean("collisions"),
        "avg_contentions": mean("contentions"),
        "avg_invalids": mean("invalids"),
        "avg_failures": mean("failures"),
        "avg_permanent_failed_robots": mean("permanent_failed_robots"),
        "avg_interrupted_tasks": mean("interrupted_tasks"),
        "avg_total_interruptions": mean("total_interruptions"),
        "sum_reward": summ("reward"),
        "sum_collisions": summ("collisions"),
        "sum_contentions": summ("contentions"),
        "sum_invalids": summ("invalids"),
        "sum_failures": summ("failures"),
        "sum_ok": summ("ok"),
    }


def save_results_csv(results: List[Dict[str, Any]], path: str):
    if not results:
        print("[warn] No per-instance results to save.")
        return

    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print(f"Per-instance CSV saved to: {path}")


def save_summary_csv(summary: Dict[str, Any], path: str):
    if not summary:
        print("[warn] No summary results to save.")
        return

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in summary.items():
            writer.writerow([k, v])

    print(f"Summary CSV saved to: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--solution_dir", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument(
        "--train_script",
        type=str,
        default="./mrta_fully_decentralized_graphtransformer_mappo_patched.py",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--max_instances", type=int, default=200)
    ap.add_argument("--map_width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)

    # evaluation environment parameters
    ap.add_argument("--failure_prob", type=float, default=0.10)
    ap.add_argument("--permanent_failure_prob", type=float, default=0.15)
    ap.add_argument("--recovery_delay", type=float, default=5.0)
    ap.add_argument("--restart_penalty", type=float, default=0.25)
    ap.add_argument("--failure_reward_penalty", type=float, default=1.5)
    ap.add_argument("--max_failures_per_episode", type=int, default=2)
    ap.add_argument("--min_progress_frac", type=float, default=0.20)
    ap.add_argument("--max_progress_frac", type=float, default=0.80)
    ap.add_argument("--max_invalid_actions", type=int, default=10)
    ap.add_argument("--downtime_blocks_selection", action="store_true")

    ap.add_argument("--collision_penalty", type=float, default=0.3)
    ap.add_argument("--idle_penalty", type=float, default=0.05)
    ap.add_argument("--task_completion_reward", type=float, default=4.0)
    ap.add_argument("--partial_progress_reward", type=float, default=2.0)
    ap.add_argument("--deadlock_penalty", type=float, default=2.5)

    ap.add_argument("--save_csv", type=str, default="eval_results.csv")
    ap.add_argument("--save_summary_csv", type=str, default="eval_summary.csv")
    args = ap.parse_args()

    # kept only for CLI compatibility
    del args.solution_dir

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device_t = torch.device(args.device)

    if not os.path.exists(args.train_script):
        raise FileNotFoundError(f"Training script not found: {args.train_script}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    mod = load_training_module(args.train_script)

    ckpt = torch.load(args.checkpoint, map_location=device_t)
    ckpt_cfg = {
        "task_in": ckpt["task_in"],
        "robot_in": ckpt["robot_in"],
        "loc_in": ckpt["loc_in"],
        "state_in": ckpt["state_in"],
        "lap_k": ckpt["lap_k"],
        "hidden": ckpt["hidden"],
        "layers": ckpt["layers"],
        "num_heads": ckpt["num_heads"],
        "task_view_radius": ckpt["task_view_radius"],
        "robot_comm_radius": ckpt["robot_comm_radius"],
        "max_candidate_tasks": ckpt["max_candidate_tasks"],
    }

    model = mod.LocalActorCritic(
        task_in=ckpt_cfg["task_in"],
        robot_in=ckpt_cfg["robot_in"],
        loc_in=ckpt_cfg["loc_in"],
        state_in=ckpt_cfg["state_in"],
        lap_k=ckpt_cfg["lap_k"],
        hidden=ckpt_cfg["hidden"],
        layers=ckpt_cfg["layers"],
        heads=ckpt_cfg["num_heads"],
    ).to(device_t)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    instances = mod.load_instances(args.data_dir, max_instances=args.max_instances)
    if not instances:
        raise RuntimeError(f"No instances found in {args.data_dir}")

    print(f"Loaded {len(instances)} instances for evaluation on {args.device}")
    print(f"Checkpoint: {args.checkpoint}")

    results = []
    for idx, inst in enumerate(instances, 1):
        res = evaluate_one_instance(mod, model, inst, device_t, args, ckpt_cfg)
        results.append(res)
        print(
            f"[{idx:4d}/{len(instances):4d}] "
            f"{res['instance']} | "
            f"reward={res['reward']:.3f} | "
            f"mk={res['makespan']:.3f} | "
            f"bal={res['balance']:.3f} | "
            f"comp={res['completion_ratio']:.3f} | "
            f"inv={res['invalid_action_rate']:.3f} | "
            f"fail={res['failure_rate']:.3f} | "
            f"ddl={res['deadline_violation_sum']:.3f} | "
            f"ok={res['ok']}"
        )

    summary = summarize(results)

    print("\n===== EVALUATION SUMMARY =====")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")

    save_results_csv(results, args.save_csv)
    save_summary_csv(summary, args.save_summary_csv)


if __name__ == "__main__":
    main()
