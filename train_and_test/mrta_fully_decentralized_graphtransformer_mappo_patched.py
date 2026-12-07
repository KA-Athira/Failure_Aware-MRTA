#!/usr/bin/env python3
"""
Fully Decentralized MRTA Scheduler — Local Heterogeneous Graph Transformer + Multi-Agent PPO
============================================================================================

This script is a decentralized extension of the uploaded centralized
`mrta_graphtransformer_ppo.py` and preserves the main concepts already implemented:

Preserved concepts
------------------
1. Heterogeneous graph representation (tasks / robots / locations)
2. DAG-depth positional encoding
3. Laplacian positional encoding
4. Failure-aware execution model with temporary/permanent robot failures
5. Deadline-aware reward shaping
6. Reward normalization
7. Graph Transformer style message passing
8. PPO-style on-policy optimization

New decentralized concepts
--------------------------
1. Robot-centric local observations (no global joint actor)
2. Shared per-robot local policy π(a_r | o_r)
3. Learned robot-to-robot coordination through message passing
4. Simultaneous multi-robot action selection
5. Conflict penalties for duplicate task claims (coordination learned implicitly)
6. Local actor + local critic (fully decentralized execution and learning)

Action space per robot
----------------------
- Choose one visible candidate task from local candidate set
- Or choose IDLE

Conflict handling
-----------------
Deterministic tie-breaking is used for duplicate task claims.
If multiple robots select the same task in the same step, the winner is chosen by
argmin(finish, duration, distance), where:
  - finish   = predicted finish time for robot r on task t
  - duration = scaled execution duration for robot r on task t
  - distance = robot-task travel distance
Losing claimants receive only a small contention penalty instead of the old all-lose blocking rule.

Run
---
python3 mrta_fully_decentralized_graphtransformer_mappo.py \
    --data_dir ./problem_instances/constraints \
    --solution_dir ./problem_instances/solutions \
    --epochs 50 \
    --episodes_per_epoch 32
"""

import os
import re
import glob
import math
import random
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:
        def __init__(self, *args, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass

# ============================================================
# IO helpers
# ============================================================

def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _split_nums(line: str) -> List[float]:
    parts = re.split(r"[,\s]+", line.strip())
    parts = [p for p in parts if p]
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except ValueError:
            nums = re.findall(r"[-+]?\d*\.?\d+", p)
            out.extend([float(x) for x in nums])
    return out


def load_durations(path: str) -> np.ndarray:
    rows = []
    for ln in _read_lines(path):
        nums = _split_nums(ln)
        if nums:
            rows.append(nums)
    if not rows:
        raise ValueError(f"Cannot parse durations: {path}")
    arr = np.array(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Duration file must be 2-D: {path}")
    return arr


def load_locations(path: str) -> np.ndarray:
    rows = []
    for ln in _read_lines(path):
        nums = _split_nums(ln)
        if len(nums) == 1:
            rows.append([nums[0]])
        elif len(nums) >= 2:
            rows.append([nums[0], nums[1]])
    if not rows:
        raise ValueError(f"Cannot parse locations: {path}")
    return np.array(rows, dtype=np.float32)


def load_wait_constraints(path: str) -> List[Tuple[int, int, float]]:
    out = []
    for ln in _read_lines(path):
        nums = _split_nums(ln)
        if len(nums) >= 2:
            i, j = int(nums[0]), int(nums[1])
            w = float(nums[2]) if len(nums) >= 3 else 0.0
            out.append((i, j, w))
    return out


def load_deadlines(path: str) -> Dict[int, float]:
    out = {}
    for ln in _read_lines(path):
        nums = _split_nums(ln)
        if len(nums) >= 2:
            out[int(nums[0])] = float(nums[1])
    return out


# ============================================================
# Dataset discovery
# ============================================================

def list_instance_bases(data_dir: str) -> List[str]:
    dur_files = glob.glob(os.path.join(data_dir, "**", "*_dur.txt"), recursive=True)
    bases = []
    for p in dur_files:
        base = p[:-len("_dur.txt")]
        if all(os.path.exists(base + s) for s in ["_loc.txt", "_wait.txt", "_ddl.txt"]):
            bases.append(base)
    bases.sort()
    return bases


@dataclass
class Instance:
    base: str
    base_name: str
    dur: np.ndarray
    locs: np.ndarray
    waits: List[Tuple[int, int, float]]
    ddl: Dict[int, float]
    num_tasks: int
    num_robots: int


def load_instances(data_dir: str, max_instances: int = 200) -> List[Instance]:
    bases = list_instance_bases(data_dir)
    if max_instances > 0:
        bases = bases[:max_instances]
    instances = []
    for base in bases:
        base_name = os.path.basename(base)
        try:
            dur   = load_durations(base + "_dur.txt")
            locs  = load_locations(base + "_loc.txt")
            waits = load_wait_constraints(base + "_wait.txt")
            ddl   = load_deadlines(base + "_ddl.txt")
        except Exception as e:
            print(f"[skip] {base_name}: {e}")
            continue
        instances.append(Instance(
            base=base, base_name=base_name,
            dur=dur, locs=locs, waits=waits, ddl=ddl,
            num_tasks=dur.shape[0], num_robots=dur.shape[1],
        ))
    return instances


# ============================================================
# Utility
# ============================================================

def make_loc_ids(locs: np.ndarray, map_width: int = 16) -> np.ndarray:
    if locs.shape[1] >= 2:
        x = np.clip(locs[:, 0].astype(np.int64), 0, map_width - 1)
        y = np.clip(locs[:, 1].astype(np.int64), 0, map_width - 1)
        return y * map_width + x
    return locs[:, 0].astype(np.int64)


def smooth_curve(x: List[float], k: int = 3) -> np.ndarray:
    if len(x) < k:
        return np.array(x, dtype=np.float32)
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(np.array(x, dtype=np.float32), kernel, mode="same")


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    logits = logits.masked_fill(mask < 0.5, -1e9)
    return F.softmax(logits, dim=dim)


# ============================================================
# Running reward normalizer
# ============================================================

class RunningMeanStd:
    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x: float):
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += (delta * delta2 - self.var) / self.count

    def normalize(self, x: float) -> float:
        return (x - self.mean) / (math.sqrt(self.var) + 1e-8)


# ============================================================
# Positional encodings
# ============================================================

def dag_depth_encoding(waits: List[Tuple[int, int, float]], num_tasks: int) -> np.ndarray:
    depth = np.zeros(num_tasks, dtype=np.float32)
    changed = True
    iters = 0
    while changed and iters < num_tasks + 5:
        changed = False
        iters += 1
        for i, j, _ in waits:
            if 0 <= i < num_tasks and 0 <= j < num_tasks:
                if depth[j] < depth[i] + 1:
                    depth[j] = depth[i] + 1
                    changed = True
    max_d = depth.max() if depth.max() > 0 else 1.0
    return depth / max_d


def laplacian_pe(waits: List[Tuple[int, int, float]], num_tasks: int, k: int = 8) -> np.ndarray:
    if num_tasks <= 1:
        return np.zeros((num_tasks, k), dtype=np.float32)

    A = np.zeros((num_tasks, num_tasks), dtype=np.float32)
    for i, j, _ in waits:
        if 0 <= i < num_tasks and 0 <= j < num_tasks:
            A[i, j] = 1.0
            A[j, i] = 1.0

    deg = A.sum(axis=1)
    D_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg + 1e-8), 0.0)
    L = np.eye(num_tasks, dtype=np.float32) - (D_inv_sqrt[:, None] * A * D_inv_sqrt[None, :])

    try:
        _, vecs = np.linalg.eigh(L)
        pe = vecs[:, 1:min(k + 1, vecs.shape[1])].astype(np.float32)
        if pe.shape[1] < k:
            pe = np.concatenate([pe, np.zeros((num_tasks, k - pe.shape[1]), dtype=np.float32)], axis=1)
        return pe
    except np.linalg.LinAlgError:
        return np.zeros((num_tasks, k), dtype=np.float32)


# ============================================================
# Local decentralized graph state
# ============================================================

@dataclass
class LocalGraphState:
    robot_id: int
    self_robot_x: torch.Tensor          # [robot_in]
    neigh_robot_x: torch.Tensor         # [Nr, robot_in]
    cand_task_x: torch.Tensor           # [U, task_in]
    cand_dag_depth: torch.Tensor        # [U, 1]
    cand_lap_pe: torch.Tensor           # [U, lap_k]
    cand_loc_x: torch.Tensor            # [U, loc_in]
    state_x: torch.Tensor               # [state_in]

    # task ids represented in candidate set
    candidate_task_ids: List[int]

    # edges
    task_task_edge_index: List[Tuple[int, int]]
    task_task_edge_feat: torch.Tensor   # [E_tt, 2]

    neigh_edge_index: List[Tuple[int, int]]
    neigh_edge_feat: torch.Tensor       # [E_nr, 2]

    # masks
    action_mask: torch.Tensor           # [U+1] (tasks + idle)


# ============================================================
# Failure-aware decentralized environment
# ============================================================

class DecentralizedMRTAEnv:
    def __init__(
        self,
        inst: Instance,
        map_width: int = 16,
        spatial_threshold: float = 1.5,
        task_view_radius: float = 4.0,
        robot_comm_radius: float = 4.0,
        max_candidate_tasks: int = 12,
        makespan_weight: float = 0.5,
        balance_weight: float = 0.2,
        deadline_penalty: float = 1.0,
        invalid_penalty: float = 2.5,
        collision_penalty: float = 0.3,
        idle_penalty: float = 0.05,
        completion_bonus: float = 20.0,
        task_completion_reward: float = 4.0,
        partial_progress_reward: float = 2.0,
        failure_prob: float = 0.10,
        permanent_failure_prob: float = 0.15,
        recovery_delay: float = 5.0,
        restart_penalty: float = 0.25,
        failure_reward_penalty: float = 1.5,
        max_failures_per_episode: int = 2,
        min_progress_frac: float = 0.20,
        max_progress_frac: float = 0.80,
        max_invalid_actions: int = 10,
        downtime_blocks_selection: bool = True,
        deadlock_penalty: float = 2.5,
        lap_k: int = 8,
    ):
        self.inst = inst
        self.map_width = map_width
        self.spatial_threshold = spatial_threshold
        self.task_view_radius = task_view_radius
        self.robot_comm_radius = robot_comm_radius
        self.max_candidate_tasks = max_candidate_tasks
        self.makespan_weight = makespan_weight
        self.balance_weight = balance_weight
        self.deadline_penalty = deadline_penalty
        self.invalid_penalty = invalid_penalty
        self.collision_penalty = collision_penalty
        self.idle_penalty = idle_penalty
        self.completion_bonus = completion_bonus
        self.task_completion_reward = task_completion_reward
        self.partial_progress_reward = partial_progress_reward
        self.failure_prob = failure_prob
        self.permanent_failure_prob = permanent_failure_prob
        self.recovery_delay = recovery_delay
        self.restart_penalty = restart_penalty
        self.failure_reward_penalty = failure_reward_penalty
        self.max_failures_per_episode = max_failures_per_episode
        self.min_progress_frac = min_progress_frac
        self.max_progress_frac = max_progress_frac
        self.max_invalid_actions = max_invalid_actions
        self.downtime_blocks_selection = downtime_blocks_selection
        self.deadlock_penalty = deadlock_penalty
        self.lap_k = lap_k

        self.task_loc_ids = make_loc_ids(inst.locs, map_width=map_width)
        self.task_xy = self._make_task_xy(inst.locs)
        self._dag_depth = dag_depth_encoding(inst.waits, inst.num_tasks)
        self._lap_pe = laplacian_pe(inst.waits, inst.num_tasks, k=lap_k)

        self.reset()

    def _make_task_xy(self, locs: np.ndarray) -> np.ndarray:
        if locs.shape[1] >= 2:
            return locs[:, :2].astype(np.float32)
        x = (locs[:, 0] % self.map_width).astype(np.float32)
        y = (locs[:, 0] // self.map_width).astype(np.float32)
        return np.stack([x, y], axis=1)

    def _robot_is_alive(self, r: int) -> bool:
        return self.failed_robot_permanent[r] < 0.5

    def _robot_temp_unavail(self, r: int) -> bool:
        return self._robot_is_alive(r) and self.robot_downtime_until[r] > self.env_clock + 1e-6

    def _robot_selectable(self, r: int) -> bool:
        if not self._robot_is_alive(r):
            return False
        if self.downtime_blocks_selection and self._robot_temp_unavail(r):
            return False
        return True

    def _robot_position(self, r: int) -> np.ndarray:
        # last completed task location, otherwise origin
        if len(self.partials[r]) == 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        last_t = self.partials[r][-1]
        return self.task_xy[last_t]

    def _dist_robot_task(self, r: int, t: int) -> float:
        return float(np.linalg.norm(self._robot_position(r) - self.task_xy[t]))

    def _dist_robot_robot(self, r1: int, r2: int) -> float:
        return float(np.linalg.norm(self._robot_position(r1) - self._robot_position(r2)))

    def _dur_scaled(self, t: int, r: int) -> float:
        return max(1e-6, float(self.inst.dur[t, r]) * float(self.task_remaining_frac[t]) * float(self.task_restart_mult[t]))

    def _earliest_start(self, task: int) -> float:
        est = 0.0
        for i, j, w in self.inst.waits:
            if j == task:
                if i not in self.task_finish_times:
                    return float("inf")
                est = max(est, self.task_finish_times[i] + w)
        return est

    def _ddl_violation(self, task: int, finish: float) -> float:
        ddl = self.inst.ddl.get(task, None)
        return max(0.0, finish - ddl) if ddl is not None else 0.0

    def _is_valid(self, r: int, t: int) -> bool:
        if self.done or t in self._scheduled_set:
            return False
        if not (0 <= r < self.inst.num_robots):
            return False
        if not self._robot_selectable(r):
            return False
        if math.isinf(self._earliest_start(t)):
            return False
        return True

    def _sample_failure_before_commit(self, r: int, t: int) -> Tuple[bool, float]:
        if self.failure_count >= self.max_failures_per_episode:
            return False, 1.0
        if random.random() >= self.failure_prob:
            return False, 1.0
        progress = float(np.clip(random.uniform(self.min_progress_frac, self.max_progress_frac), 0.0, 0.95))
        return True, progress

    def _predicted_start_finish(self, r: int, t: int) -> Tuple[float, float, float]:
        est = self._earliest_start(t)
        start_time = max(self.robot_times[r], est)
        duration = self._dur_scaled(t, r)
        finish_time = start_time + duration
        return start_time, finish_time, duration

    def _tie_break_key(self, r: int, t: int) -> Tuple[float, float, float]:
        _start, finish, duration = self._predicted_start_finish(r, t)
        distance = self._dist_robot_task(r, t)
        return (float(finish), float(duration), float(distance))

    def _avoidable_idle(self, r: int, lgs: LocalGraphState) -> bool:
        if not self._robot_selectable(r):
            return False
        if len(lgs.candidate_task_ids) == 0:
            return False
        if lgs.action_mask.numel() <= 1:
            return False
        return bool(torch.any(lgs.action_mask[:-1] > 0.5).item())

    def _update_clock(self):
        alive = [r for r in range(self.inst.num_robots) if self._robot_is_alive(r)]
        if alive:
            self.env_clock = float(np.min(self.robot_times[alive]))

    def reset(self) -> Dict[int, LocalGraphState]:
        R = self.inst.num_robots
        T = self.inst.num_tasks
        self.partials: List[List[int]] = [[] for _ in range(R)]
        self._scheduled_set: set = set()
        self.done = False

        self.robot_times = np.zeros(R, dtype=np.float32)
        self.task_finish_times: Dict[int, float] = {}
        self.task_start_times: Dict[int, float] = {}

        self.invalid_count = 0
        self.failure_count = 0
        self.attempted = 0

        self.failed_robot_permanent = np.zeros(R, dtype=np.float32)
        self.robot_downtime_until = np.zeros(R, dtype=np.float32)

        self.task_remaining_frac = np.ones(T, dtype=np.float32)
        self.task_restart_mult = np.ones(T, dtype=np.float32)
        self.task_interruptions = np.zeros(T, dtype=np.float32)
        self.failure_history = np.zeros(R, dtype=np.float32)

        self.env_clock = 0.0
        return self.get_all_local_states()

    def get_all_local_states(self) -> Dict[int, LocalGraphState]:
        return {r: self.build_local_state(r) for r in range(self.inst.num_robots)}

    def build_local_state(self, r: int) -> LocalGraphState:
        T = self.inst.num_tasks
        R = self.inst.num_robots

        assigned_robot = [-1] * T
        for rr in range(R):
            for tt in self.partials[rr]:
                assigned_robot[tt] = rr

        dur_sc = self.inst.dur * self.task_remaining_frac.reshape(-1, 1) * self.task_restart_mult.reshape(-1, 1)

        # candidate tasks visible to robot r
        unscheduled = [t for t in range(T) if t not in self._scheduled_set]
        cand = []
        for t in unscheduled:
            d = self._dist_robot_task(r, t)
            if d <= self.task_view_radius or len(unscheduled) <= self.max_candidate_tasks:
                cand.append((d, t))
        cand.sort(key=lambda x: x[0])
        candidate_task_ids = [t for _, t in cand[:self.max_candidate_tasks]]
        if len(candidate_task_ids) == 0 and len(unscheduled) > 0:
            # fallback: nearest tasks
            fallback = sorted([(self._dist_robot_task(r, t), t) for t in unscheduled], key=lambda x: x[0])
            candidate_task_ids = [t for _, t in fallback[:self.max_candidate_tasks]]

        # task features
        task_rows = []
        loc_rows = []
        depth_rows = []
        lap_rows = []
        action_mask = []
        for t in candidate_task_ids:
            dur_min = float(dur_sc[t].min())
            dur_max = float(dur_sc[t].max())
            dur_mean = float(dur_sc[t].mean())
            dur_std = float(dur_sc[t].std())
            ddl = float(self.inst.ddl.get(t, -1.0))
            sched_flag = 1.0 if assigned_robot[t] >= 0 else 0.0
            est = self._earliest_start(t)
            valid = 1.0 if self._is_valid(r, t) else 0.0
            dist = self._dist_robot_task(r, t)

            task_rows.append([
                sched_flag, dur_min, dur_max, dur_mean, dur_std, ddl,
                float(self.task_remaining_frac[t]), float(self.task_interruptions[t]),
                float(est if not math.isinf(est) else 1e6), dist, valid,
            ])
            loc_id = int(self.task_loc_ids[t])
            total_loc = float(np.sum(self.task_loc_ids == loc_id))
            uns_loc = float(np.sum([(tt not in self._scheduled_set) and (self.task_loc_ids[tt] == loc_id) for tt in range(T)]))
            loc_rows.append([total_loc, uns_loc])
            depth_rows.append([float(self._dag_depth[t])])
            lap_rows.append(self._lap_pe[t].tolist())
            action_mask.append(valid)

        action_mask.append(1.0)  # idle always valid

        if len(task_rows) == 0:
            cand_task_x = torch.zeros((0, 11), dtype=torch.float32)
            cand_loc_x = torch.zeros((0, 2), dtype=torch.float32)
            cand_dag = torch.zeros((0, 1), dtype=torch.float32)
            cand_lap = torch.zeros((0, self.lap_k), dtype=torch.float32)
        else:
            cand_task_x = torch.tensor(np.array(task_rows, dtype=np.float32), dtype=torch.float32)
            cand_loc_x = torch.tensor(np.array(loc_rows, dtype=np.float32), dtype=torch.float32)
            cand_dag = torch.tensor(np.array(depth_rows, dtype=np.float32), dtype=torch.float32)
            cand_lap = torch.tensor(np.array(lap_rows, dtype=np.float32), dtype=torch.float32)

        # self robot
        self_robot_x = torch.tensor([
            float(len(self.partials[r])),
            float(self.robot_times[r]),
            float(self.failed_robot_permanent[r]),
            float(1.0 if self._robot_temp_unavail(r) else 0.0),
            float(1.0 if self._robot_selectable(r) else 0.0),
            float(max(0.0, self.robot_downtime_until[r] - self.env_clock)),
            float(self.failure_history[r]),
        ], dtype=torch.float32)

        # neighboring robots
        neigh_rows = []
        neigh_edge_index = []
        neigh_edge_feat = []
        neigh_ids = []
        for rr in range(R):
            if rr == r:
                continue
            drr = self._dist_robot_robot(r, rr)
            if drr <= self.robot_comm_radius:
                neigh_ids.append(rr)
                neigh_rows.append([
                    float(len(self.partials[rr])),
                    float(self.robot_times[rr]),
                    float(self.failed_robot_permanent[rr]),
                    float(1.0 if self._robot_temp_unavail(rr) else 0.0),
                    float(1.0 if self._robot_selectable(rr) else 0.0),
                    float(max(0.0, self.robot_downtime_until[rr] - self.env_clock)),
                    float(self.failure_history[rr]),
                ])
                # edge from neighbor idx -> self single anchor 0
                neigh_edge_index.append((len(neigh_ids) - 1, 0))
                neigh_edge_feat.append([drr, abs(float(self.robot_times[rr] - self.robot_times[r]))])

        neigh_robot_x = torch.tensor(np.array(neigh_rows, dtype=np.float32), dtype=torch.float32) if len(neigh_rows) > 0 else torch.zeros((0, 7), dtype=torch.float32)
        neigh_edge_feat_t = torch.tensor(np.array(neigh_edge_feat, dtype=np.float32), dtype=torch.float32) if len(neigh_edge_feat) > 0 else torch.zeros((0, 2), dtype=torch.float32)

        # local task-task edges among candidates
        id_to_local = {t: i for i, t in enumerate(candidate_task_ids)}
        tt_edges = []
        tt_feat = []
        for i, j, w in self.inst.waits:
            if i in id_to_local and j in id_to_local:
                li, lj = id_to_local[i], id_to_local[j]
                tt_edges.append((li, lj))
                tt_feat.append([float(w), float(np.min(dur_sc[i]))])
        for i in range(len(candidate_task_ids)):
            ti = candidate_task_ids[i]
            for j in range(len(candidate_task_ids)):
                if i == j:
                    continue
                tj = candidate_task_ids[j]
                d = float(np.linalg.norm(self.task_xy[ti] - self.task_xy[tj]))
                if d <= self.spatial_threshold:
                    tt_edges.append((i, j))
                    tt_feat.append([0.0, d])
        tt_feat_t = torch.tensor(np.array(tt_feat, dtype=np.float32), dtype=torch.float32) if len(tt_feat) > 0 else torch.zeros((0, 2), dtype=torch.float32)

        load_counts = np.array([len(p) for p in self.partials], dtype=np.float32)
        load_times = self.robot_times.copy()
        state_x = torch.tensor([
            float(T),
            float(len(unscheduled)),
            float(R),
            float(np.mean(load_counts)),
            float(np.std(load_counts)),
            float(np.mean(load_times)),
            float(np.std(load_times)),
            float(self.failure_count),
            float(self.invalid_count),
            float(self.env_clock),
            float(np.sum([1.0 if self._robot_temp_unavail(rr) else 0.0 for rr in range(R)])),
            float(np.sum(self.failed_robot_permanent)),
            float(len(candidate_task_ids)),
        ], dtype=torch.float32)

        return LocalGraphState(
            robot_id=r,
            self_robot_x=self_robot_x,
            neigh_robot_x=neigh_robot_x,
            cand_task_x=cand_task_x,
            cand_dag_depth=cand_dag,
            cand_lap_pe=cand_lap,
            cand_loc_x=cand_loc_x,
            state_x=state_x,
            candidate_task_ids=candidate_task_ids,
            task_task_edge_index=tt_edges,
            task_task_edge_feat=tt_feat_t,
            neigh_edge_index=neigh_edge_index,
            neigh_edge_feat=neigh_edge_feat_t,
            action_mask=torch.tensor(np.array(action_mask, dtype=np.float32), dtype=torch.float32),
        )

    def step(self, joint_actions: Dict[int, int]) -> Tuple[Dict[int, LocalGraphState], Dict[int, float], bool, Dict]:
        """
        joint_actions[r] = local action index
          - 0..U-1 selects local candidate task
          - U means idle

        Duplicate task claims are resolved deterministically with
        argmin(finish, duration, distance). Losing claimants receive only
        a small contention penalty.
        """
        if self.done:
            return self.get_all_local_states(), {r: 0.0 for r in range(self.inst.num_robots)}, True, {}

        local_states = self.get_all_local_states()
        chosen_task_per_robot: Dict[int, Optional[int]] = {}
        rewards = {r: 0.0 for r in range(self.inst.num_robots)}
        info = {"collisions": 0, "contentions": 0, "failures": 0, "invalids": 0}

        for r in range(self.inst.num_robots):
            self.attempted += 1
            lgs = local_states[r]
            a = int(joint_actions.get(r, len(lgs.candidate_task_ids)))
            if a >= len(lgs.candidate_task_ids):
                chosen_task_per_robot[r] = None
                if self._avoidable_idle(r, lgs):
                    rewards[r] -= self.idle_penalty
            else:
                chosen_task_per_robot[r] = lgs.candidate_task_ids[a]

        task_claims: Dict[int, List[int]] = {}
        for r, t in chosen_task_per_robot.items():
            if t is not None:
                task_claims.setdefault(t, []).append(r)

        robots_allowed_to_execute = set()
        for t, rs in task_claims.items():
            if len(rs) == 1:
                robots_allowed_to_execute.add(rs[0])
                continue

            info["collisions"] += 1
            info["contentions"] += len(rs) - 1
            winner = min(rs, key=lambda rr: self._tie_break_key(rr, t))
            robots_allowed_to_execute.add(winner)
            for rr in rs:
                if rr != winner:
                    rewards[rr] -= self.collision_penalty

        for r, t in chosen_task_per_robot.items():
            if t is None or r not in robots_allowed_to_execute:
                continue

            if not self._is_valid(r, t):
                self.invalid_count += 1
                info["invalids"] += 1
                rewards[r] -= self.invalid_penalty
                continue

            will_fail, progress = self._sample_failure_before_commit(r, t)
            est = self._earliest_start(t)
            start_time = max(self.robot_times[r], est)
            old_remaining = float(self.task_remaining_frac[t])
            full_dur = self._dur_scaled(t, r)
            effective_dur = full_dur * (progress if will_fail else 1.0)
            finish_time = start_time + effective_dur

            before_loads = self.robot_times.copy()
            after_loads = before_loads.copy()
            after_loads[r] = finish_time
            delta_mk = float(np.max(after_loads)) - float(np.max(before_loads))
            delta_bal = float(np.std(after_loads)) - float(np.std(before_loads))
            ddl_viol = self._ddl_violation(t, start_time + full_dur)

            reward = (
                -self.makespan_weight * delta_mk
                -self.balance_weight * delta_bal
                -self.deadline_penalty * ddl_viol
            )

            if will_fail:
                info["failures"] += 1
                self.failure_count += 1
                self.failure_history[r] += 1.0
                remaining = float(self.task_remaining_frac[t] * (1.0 - progress))
                self.task_remaining_frac[t] = max(0.05, remaining)
                self.task_restart_mult[t] *= (1.0 + self.restart_penalty)
                self.task_interruptions[t] += 1.0

                progress_delta = max(0.0, old_remaining - float(self.task_remaining_frac[t]))
                reward += self.partial_progress_reward * progress_delta
                reward -= self.failure_reward_penalty * (1.0 - min(float(progress), 1.0))

                if random.random() < self.permanent_failure_prob:
                    self.failed_robot_permanent[r] = 1.0
                    self.robot_downtime_until[r] = finish_time
                    self.robot_times[r] = finish_time
                else:
                    recover_until = finish_time + self.recovery_delay
                    self.robot_downtime_until[r] = max(self.robot_downtime_until[r], recover_until)
                    self.robot_times[r] = max(self.robot_times[r], recover_until)
            else:
                self.partials[r].append(t)
                self._scheduled_set.add(t)
                self.robot_times[r] = finish_time
                self.robot_downtime_until[r] = max(self.robot_downtime_until[r], finish_time)
                self.task_start_times[t] = start_time
                self.task_finish_times[t] = finish_time
                self.task_remaining_frac[t] = 0.0
                self.task_restart_mult[t] = 1.0

                progress_delta = max(0.0, old_remaining - float(self.task_remaining_frac[t]))
                reward += self.partial_progress_reward * progress_delta
                reward += self.task_completion_reward

            rewards[r] += reward

        self._update_clock()

        if len(self._scheduled_set) == self.inst.num_tasks:
            self.done = True
            final_mk = float(np.max(self.robot_times))
            final_bal = float(np.std(self.robot_times))
            bonus = self.completion_bonus - 0.1 * final_mk - 0.05 * final_bal
            for r in rewards.keys():
                rewards[r] += bonus
        else:
            any_valid = False
            for r in range(self.inst.num_robots):
                for t in range(self.inst.num_tasks):
                    if t not in self._scheduled_set and self._is_valid(r, t):
                        any_valid = True
                        break
                if any_valid:
                    break

            if not any_valid:
                recoverable = any(
                    self._robot_is_alive(r) and self._robot_temp_unavail(r)
                    for r in range(self.inst.num_robots)
                )
                if recoverable:
                    self.env_clock = float(min(
                        self.robot_downtime_until[r]
                        for r in range(self.inst.num_robots)
                        if self._robot_is_alive(r) and self._robot_temp_unavail(r)
                    ))
                else:
                    self.done = True
                    for r in rewards.keys():
                        rewards[r] -= self.deadlock_penalty

        if self.invalid_count >= self.max_invalid_actions:
            self.done = True

        return self.get_all_local_states(), rewards, self.done, info

    def final_makespan(self) -> float:
        return float(np.max(self.robot_times))

    def final_balance(self) -> float:
        return float(np.std(self.robot_times)) if self.inst.num_robots > 1 else 0.0

    def invalid_action_rate(self) -> float:
        return float(self.invalid_count / max(self.attempted, 1))

    def failure_rate(self) -> float:
        return float(self.failure_count / max(self.attempted, 1))


# ============================================================
# Lightweight graph transformer components
# ============================================================

class LocalTaskSelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int = 4, edge_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        assert hidden % heads == 0
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Linear(edge_dim, heads, bias=False)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden * 2, hidden)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: List[Tuple[int, int]], edge_feat: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0 or len(edge_index) == 0:
            return x
        device = x.device
        src = torch.tensor([i for i, _ in edge_index], dtype=torch.long, device=device)
        dst = torch.tensor([j for _, j in edge_index], dtype=torch.long, device=device)
        Q = self.q(x[dst]).view(-1, self.heads, self.head_dim)
        K = self.k(x[src]).view(-1, self.heads, self.head_dim)
        V = self.v(x[src]).view(-1, self.heads, self.head_dim)
        score = (Q * K).sum(-1) / math.sqrt(self.head_dim)
        if edge_feat.numel() > 0:
            score = score + self.edge_bias(edge_feat.to(device))

        out = torch.zeros((x.shape[0], self.heads, self.head_dim), device=device)
        for d in range(x.shape[0]):
            mask = (dst == d)
            if mask.sum() == 0:
                continue
            alpha = F.softmax(score[mask], dim=0)
            out[d] = (alpha.unsqueeze(-1) * V[mask]).sum(dim=0)
        out = out.reshape(x.shape[0], self.hidden)
        x2 = self.norm1(x + self.dropout(self.o(out)))
        return self.norm2(x2 + self.ffn(x2))


class NeighborMessagePassing(nn.Module):
    def __init__(self, hidden: int, edge_dim: int = 2):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(hidden + edge_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.upd = nn.GRUCell(hidden, hidden)

    def forward(self, self_h: torch.Tensor, neigh_h: torch.Tensor, neigh_edge_index: List[Tuple[int, int]], neigh_edge_feat: torch.Tensor) -> torch.Tensor:
        if neigh_h.shape[0] == 0 or len(neigh_edge_index) == 0:
            return self_h
        device = self_h.device
        msgs = []
        for idx, (src, _dst) in enumerate(neigh_edge_index):
            ef = neigh_edge_feat[idx].to(device)
            m = self.msg(torch.cat([neigh_h[src], ef], dim=0))
            msgs.append(m)
        agg = torch.stack(msgs, dim=0).sum(dim=0)
        return self.upd(agg.unsqueeze(0), self_h.unsqueeze(0)).squeeze(0)


class LocalHeteroEncoder(nn.Module):
    def __init__(
        self,
        task_in: int,
        robot_in: int,
        loc_in: int,
        state_in: int,
        lap_k: int,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden = hidden
        self.layers = layers

        self.task_proj = nn.Linear(task_in + 1 + lap_k + loc_in, hidden)
        self.robot_proj = nn.Linear(robot_in, hidden)
        self.neigh_proj = nn.Linear(robot_in, hidden)
        self.state_proj = nn.Linear(state_in, hidden)

        self.task_layers = nn.ModuleList([LocalTaskSelfAttention(hidden, heads, edge_dim=2, dropout=dropout) for _ in range(layers)])
        self.neigh_layers = nn.ModuleList([NeighborMessagePassing(hidden, edge_dim=2) for _ in range(layers)])
        self.task_to_robot = nn.ModuleList([nn.MultiheadAttention(hidden, num_heads=heads, dropout=dropout, batch_first=True) for _ in range(layers)])
        self.state_to_task = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.state_to_robot = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.task_norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.robot_norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

    def forward(self, gs: LocalGraphState, device: torch.device):
        task_x = torch.cat([gs.cand_task_x.to(device), gs.cand_dag_depth.to(device), gs.cand_lap_pe.to(device), gs.cand_loc_x.to(device)], dim=1) if gs.cand_task_x.shape[0] > 0 else torch.zeros((0, self.task_proj.in_features), device=device)
        task_h = F.gelu(self.task_proj(task_x)) if task_x.shape[0] > 0 else torch.zeros((0, self.hidden), device=device)
        self_h = F.gelu(self.robot_proj(gs.self_robot_x.to(device)))
        neigh_h = F.gelu(self.neigh_proj(gs.neigh_robot_x.to(device))) if gs.neigh_robot_x.shape[0] > 0 else torch.zeros((0, self.hidden), device=device)
        state_h = F.gelu(self.state_proj(gs.state_x.to(device)))

        for l in range(self.layers):
            if task_h.shape[0] > 0:
                task_h = self.task_layers[l](task_h, gs.task_task_edge_index, gs.task_task_edge_feat)
                # task -> robot attention
                q = self_h.unsqueeze(0).unsqueeze(0)
                kv = task_h.unsqueeze(0)
                attn_out, _ = self.task_to_robot[l](q, kv, kv)
                robot_from_tasks = attn_out.squeeze(0).squeeze(0)
            else:
                robot_from_tasks = torch.zeros_like(self_h)

            self_h = self.neigh_layers[l](self_h, neigh_h, gs.neigh_edge_index, gs.neigh_edge_feat)
            self_h = self.robot_norm[l](self_h + robot_from_tasks + self.state_to_robot[l](state_h))

            if task_h.shape[0] > 0:
                task_h = self.task_norm[l](task_h + self_h.unsqueeze(0) + self.state_to_task[l](state_h).unsqueeze(0))

        return task_h, self_h, neigh_h, state_h


# ============================================================
# Decentralized actor-critic
# ============================================================

class LocalActorCritic(nn.Module):
    def __init__(
        self,
        task_in: int,
        robot_in: int,
        loc_in: int,
        state_in: int,
        lap_k: int,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = LocalHeteroEncoder(task_in, robot_in, loc_in, state_in, lap_k, hidden, layers, heads, dropout)
        self.task_score = nn.Linear(hidden * 3, 1)
        self.idle_score = nn.Linear(hidden * 2, 1)
        self.value_head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, gs: LocalGraphState, device: torch.device) -> Dict[str, torch.Tensor]:
        task_h, self_h, neigh_h, state_h = self.encoder(gs, device)
        ctx = torch.cat([self_h, state_h], dim=0)

        if task_h.shape[0] > 0:
            rep = torch.cat([task_h, ctx.unsqueeze(0).expand(task_h.shape[0], -1)], dim=1)
            task_logits = self.task_score(rep).squeeze(-1)
        else:
            task_logits = torch.zeros((0,), device=device)

        idle_logit = self.idle_score(ctx.unsqueeze(0)).squeeze(0).squeeze(-1)
        logits = torch.cat([task_logits, idle_logit.unsqueeze(0)], dim=0)
        mask = gs.action_mask.to(device)
        logits = logits.masked_fill(mask < 0.5, -1e9)
        value = self.value_head(ctx.unsqueeze(0)).squeeze(0).squeeze(-1)
        return {"logits": logits, "value": value}

    def sample_action(self, gs: LocalGraphState, device: torch.device):
        out = self.forward(gs, device)
        dist = torch.distributions.Categorical(logits=out["logits"])
        a = dist.sample()
        logp = dist.log_prob(a)
        ent = dist.entropy()
        return int(a.item()), logp, ent, out["value"]

    def evaluate_action(self, gs: LocalGraphState, action: int, device: torch.device):
        out = self.forward(gs, device)
        dist = torch.distributions.Categorical(logits=out["logits"])
        a = torch.tensor(action, dtype=torch.long, device=device)
        return dist.log_prob(a), dist.entropy(), out["value"]


# ============================================================
# PPO buffer
# ============================================================

@dataclass
class AgentTransition:
    gs: LocalGraphState
    action: int
    logp: float
    value: float
    reward: float
    done: bool
    entropy: float


class AgentRolloutBuffer:
    def __init__(self):
        self.data: Dict[int, List[AgentTransition]] = {}

    def clear(self):
        self.data = {}

    def add(self, robot_id: int, tr: AgentTransition):
        self.data.setdefault(robot_id, []).append(tr)

    def all_transitions(self) -> List[AgentTransition]:
        out = []
        for lst in self.data.values():
            out.extend(lst)
        return out


# ============================================================
# PPO update
# ============================================================

def _compute_gae_for_list(transitions: List[AgentTransition], gamma: float, lam: float, device: torch.device):
    rewards = [t.reward for t in transitions]
    values = [t.value for t in transitions] + [0.0]
    dones = [t.done for t in transitions]
    adv = []
    gae = 0.0
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * (1.0 - float(dones[step])) - values[step]
        gae = delta + gamma * lam * (1.0 - float(dones[step])) * gae
        adv.insert(0, gae)
    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
    ret_t = adv_t + torch.tensor(values[:-1], dtype=torch.float32, device=device)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    return adv_t, ret_t


def ppo_update(
    model: LocalActorCritic,
    buffer: AgentRolloutBuffer,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    reward_normalizer: Optional[RunningMeanStd] = None,
):
    all_transitions = buffer.all_transitions()
    if len(all_transitions) == 0:
        return 0.0, 0.0, 0.0

    if reward_normalizer is not None:
        for tr in all_transitions:
            reward_normalizer.update(tr.reward)
            tr.reward = reward_normalizer.normalize(tr.reward)

    dataset = []
    for robot_id, trs in buffer.data.items():
        adv_t, ret_t = _compute_gae_for_list(trs, gamma, lam, device)
        for i, tr in enumerate(trs):
            dataset.append((tr.gs, tr.action, tr.logp, adv_t[i], ret_t[i]))

    total_pl = 0.0
    total_vl = 0.0
    total_ent = 0.0
    n = 0

    for _ in range(ppo_epochs):
        random.shuffle(dataset)
        for gs, action, old_logp, adv, ret in dataset:
            new_logp, ent, value = model.evaluate_action(gs, action, device)
            old_logp_t = torch.tensor(old_logp, dtype=torch.float32, device=device)
            ratio = torch.exp(new_logp - old_logp_t)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2)
            value_loss = F.mse_loss(value.unsqueeze(0), ret.unsqueeze(0))
            loss = policy_loss + value_coef * value_loss - entropy_coef * ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            total_pl += float(policy_loss.item())
            total_vl += float(value_loss.item())
            total_ent += float(ent.item())
            n += 1

    n = max(n, 1)
    return total_pl / n, total_vl / n, total_ent / n


# ============================================================
# Plotting
# ============================================================

def plot_training_curves(
    logdir: str,
    rewards: List[float],
    policy_losses: List[float],
    value_losses: List[float],
    entropies: List[float],
    episode_lengths: List[float],
    makespans: List[float],
    balances: List[float],
    invalid_rates: List[float],
    failure_rates: List[float],
):
    os.makedirs(logdir, exist_ok=True)
    epochs = np.arange(1, len(rewards) + 1)

    def _plot(fig_path: str, use_smooth: bool):
        plt.figure(figsize=(18, 14))
        def maybe(x):
            return smooth_curve(x) if use_smooth else np.array(x, dtype=np.float32)
        items = [
            ("Reward", maybe(rewards), "Reward"),
            ("Policy Loss", maybe(policy_losses), "Policy Loss"),
            ("Value Loss", maybe(value_losses), "Value Loss"),
            ("Entropy", maybe(entropies), "Entropy"),
            ("Episode Length", maybe(episode_lengths), "Steps"),
            ("Makespan", maybe(makespans), "Makespan"),
            ("Workload Balance", maybe(balances), "Std Workload"),
            ("Invalid Rate", maybe(invalid_rates), "Rate"),
            ("Failure Rate", maybe(failure_rates), "Rate"),
        ]
        for i, (title, vals, ylabel) in enumerate(items, 1):
            plt.subplot(3, 3, i)
            plt.plot(epochs, vals, marker="o", markersize=3)
            plt.title(title + (" (Smoothed)" if use_smooth else ""), fontsize=9)
            plt.xlabel("Epoch")
            plt.ylabel(ylabel, fontsize=8)
            plt.grid(True)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()

    _plot(os.path.join(logdir, "training_raw.png"), False)
    _plot(os.path.join(logdir, "training_smoothed.png"), True)
    print("Plots saved to", logdir)


# ============================================================
# Training loop
# ============================================================

def train(
    data_dir: str,
    solution_dir: str,
    logdir: str,
    device: str = "cuda",
    epochs: int = 50,
    episodes_per_epoch: int = 32,
    lr: float = 3e-4,
    hidden: int = 128,
    layers: int = 2,
    num_heads: int = 4,
    lap_k: int = 8,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    max_instances: int = 200,
    map_width: int = 16,
    seed: int = 0,
    failure_prob_start: float = 0.0,
    failure_prob_end: float = 0.10,
    permanent_failure_prob: float = 0.15,
    recovery_delay: float = 5.0,
    restart_penalty: float = 0.25,
    failure_reward_penalty: float = 1.5,
    max_failures_per_episode: int = 2,
    min_progress_frac: float = 0.20,
    max_progress_frac: float = 0.80,
    max_invalid_actions: int = 10,
    downtime_blocks_selection: bool = True,
    task_view_radius: float = 4.0,
    robot_comm_radius: float = 4.0,
    max_candidate_tasks: int = 12,
    collision_penalty: float = 0.3,
    idle_penalty: float = 0.05,
    task_completion_reward: float = 4.0,
    partial_progress_reward: float = 2.0,
    deadlock_penalty: float = 2.5,
):
    del solution_dir

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    device_t = torch.device(device)

    instances = load_instances(data_dir, max_instances=max_instances)
    if not instances:
        raise RuntimeError("No instances found in: " + data_dir)
    print(f"Loaded {len(instances)} instances. Device: {device}")

    probe_env = DecentralizedMRTAEnv(
        instances[0],
        map_width=map_width,
        task_view_radius=task_view_radius,
        robot_comm_radius=robot_comm_radius,
        max_candidate_tasks=max_candidate_tasks,
        lap_k=lap_k,
        collision_penalty=collision_penalty,
        idle_penalty=idle_penalty,
        task_completion_reward=task_completion_reward,
        partial_progress_reward=partial_progress_reward,
        deadlock_penalty=deadlock_penalty,
    )
    probe_states = probe_env.reset()
    gs0 = probe_states[0]

    task_in = gs0.cand_task_x.shape[1] if gs0.cand_task_x.ndim == 2 else 11
    robot_in = gs0.self_robot_x.shape[0]
    loc_in = gs0.cand_loc_x.shape[1] if gs0.cand_loc_x.ndim == 2 and gs0.cand_loc_x.shape[0] > 0 else 2
    state_in = gs0.state_x.shape[0]

    model = LocalActorCritic(
        task_in=task_in,
        robot_in=robot_in,
        loc_in=loc_in,
        state_in=state_in,
        lap_k=lap_k,
        hidden=hidden,
        layers=layers,
        heads=num_heads,
    ).to(device_t)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(logdir, exist_ok=True)
    writer = SummaryWriter(log_dir=logdir)

    reward_normalizer = RunningMeanStd()
    buffer = AgentRolloutBuffer()

    epoch_rewards, epoch_policy_losses, epoch_value_losses = [], [], []
    epoch_entropies, epoch_lengths, epoch_makespans = [], [], []
    epoch_balances, epoch_invalid_rates, epoch_failure_rates = [], [], []

    global_step = 0

    for ep in range(epochs):
        model.train()
        frac = ep / max(epochs - 1, 1)
        failure_prob = failure_prob_start + frac * (failure_prob_end - failure_prob_start)

        ep_rewards, ep_ploss, ep_vloss = [], [], []
        ep_ent, ep_len, ep_mk = [], [], []
        ep_bal, ep_inv, ep_fail = [], [], []

        for epi in range(episodes_per_epoch):
            inst = random.choice(instances)
            env = DecentralizedMRTAEnv(
                inst,
                map_width=map_width,
                task_view_radius=task_view_radius,
                robot_comm_radius=robot_comm_radius,
                max_candidate_tasks=max_candidate_tasks,
                failure_prob=failure_prob,
                permanent_failure_prob=permanent_failure_prob,
                recovery_delay=recovery_delay,
                restart_penalty=restart_penalty,
                failure_reward_penalty=failure_reward_penalty,
                max_failures_per_episode=max_failures_per_episode,
                min_progress_frac=min_progress_frac,
                max_progress_frac=max_progress_frac,
                max_invalid_actions=max_invalid_actions,
                downtime_blocks_selection=downtime_blocks_selection,
                lap_k=lap_k,
                collision_penalty=collision_penalty,
                idle_penalty=idle_penalty,
                task_completion_reward=task_completion_reward,
                partial_progress_reward=partial_progress_reward,
                deadlock_penalty=deadlock_penalty,
            )

            states = env.reset()
            buffer.clear()
            done = False
            steps = 0
            max_steps = 4 * inst.num_tasks + 8
            total_reward = 0.0

            while not done and steps < max_steps:
                joint_actions = {}
                logs = {}
                for r in range(inst.num_robots):
                    a, logp, ent, val = model.sample_action(states[r], device_t)
                    joint_actions[r] = a
                    logs[r] = (logp, ent, val)

                next_states, reward_dict, done, info = env.step(joint_actions)

                for r in range(inst.num_robots):
                    logp, ent, val = logs[r]
                    buffer.add(r, AgentTransition(
                        gs=states[r],
                        action=joint_actions[r],
                        logp=float(logp.item()),
                        value=float(val.item()),
                        reward=float(reward_dict[r]),
                        done=done,
                        entropy=float(ent.item()),
                    ))
                    total_reward += float(reward_dict[r])

                states = next_states
                steps += 1

            pl, vl, ent_mean = ppo_update(
                model, buffer, optimizer, device_t,
                gamma=gamma, lam=lam, clip_eps=clip_eps,
                ppo_epochs=ppo_epochs, value_coef=value_coef,
                entropy_coef=entropy_coef, max_grad_norm=max_grad_norm,
                reward_normalizer=reward_normalizer,
            )

            ep_rewards.append(total_reward)
            ep_ploss.append(pl)
            ep_vloss.append(vl)
            ep_ent.append(ent_mean)
            ep_len.append(steps)
            ep_mk.append(env.final_makespan())
            ep_bal.append(env.final_balance())
            ep_inv.append(env.invalid_action_rate())
            ep_fail.append(env.failure_rate())

            if global_step % 20 == 0:
                writer.add_scalar("train/reward", total_reward, global_step)
                writer.add_scalar("train/policy_loss", pl, global_step)
                writer.add_scalar("train/value_loss", vl, global_step)
                writer.add_scalar("train/entropy", ent_mean, global_step)
                writer.add_scalar("train/makespan", ep_mk[-1], global_step)
                writer.add_scalar("train/failure_prob", failure_prob, global_step)
            global_step += 1

        scheduler.step()

        mr = float(np.mean(ep_rewards))
        mpl = float(np.mean(ep_ploss))
        mvl = float(np.mean(ep_vloss))
        men = float(np.mean(ep_ent))
        mle = float(np.mean(ep_len))
        mmk = float(np.mean(ep_mk))
        mba = float(np.mean(ep_bal))
        minv = float(np.mean(ep_inv))
        mfa = float(np.mean(ep_fail))

        epoch_rewards.append(mr)
        epoch_policy_losses.append(mpl)
        epoch_value_losses.append(mvl)
        epoch_entropies.append(men)
        epoch_lengths.append(mle)
        epoch_makespans.append(mmk)
        epoch_balances.append(mba)
        epoch_invalid_rates.append(minv)
        epoch_failure_rates.append(mfa)

        print(
            f"[epoch {ep+1:3d}/{epochs}]  reward={mr:8.3f}  mk={mmk:7.3f}  bal={mba:6.3f}  "
            f"policy={mpl:7.4f}  value={mvl:7.4f}  ent={men:6.3f}  inv={minv:.3f}  "
            f"fail_rate={mfa:.3f}  fp={failure_prob:.3f}",
            flush=True
        )

    ckpt = os.path.join(logdir, "decentralized_mrta_local_graph_mappo.pt")
    torch.save({
        "model_state": model.state_dict(),
        "task_in": task_in,
        "robot_in": robot_in,
        "loc_in": loc_in,
        "state_in": state_in,
        "lap_k": lap_k,
        "hidden": hidden,
        "layers": layers,
        "num_heads": num_heads,
        "task_view_radius": task_view_radius,
        "robot_comm_radius": robot_comm_radius,
        "max_candidate_tasks": max_candidate_tasks,
    }, ckpt)
    print("Checkpoint saved:", ckpt)

    plot_training_curves(
        logdir=logdir,
        rewards=epoch_rewards,
        policy_losses=epoch_policy_losses,
        value_losses=epoch_value_losses,
        entropies=epoch_entropies,
        episode_lengths=epoch_lengths,
        makespans=epoch_makespans,
        balances=epoch_balances,
        invalid_rates=epoch_invalid_rates,
        failure_rates=epoch_failure_rates,
    )
    writer.close()


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Fully Decentralized MRTA Local-Graph Transformer + Multi-Agent PPO")
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--solution_dir", type=str, required=True)
    ap.add_argument("--logdir", type=str, default="runs/decentralized_mrta_local_graph")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--episodes_per_epoch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--lap_k", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--value_coef", type=float, default=0.5)
    ap.add_argument("--entropy_coef", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--max_instances", type=int, default=1000)
    ap.add_argument("--map_width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--failure_prob_start", type=float, default=0.0)
    ap.add_argument("--failure_prob_end", type=float, default=0.10)
    ap.add_argument("--permanent_failure_prob", type=float, default=0.15)
    ap.add_argument("--recovery_delay", type=float, default=5.0)
    ap.add_argument("--restart_penalty", type=float, default=0.25)
    ap.add_argument("--failure_reward_penalty", type=float, default=5.0)
    ap.add_argument("--max_failures_per_episode", type=int, default=2)
    ap.add_argument("--min_progress_frac", type=float, default=0.20)
    ap.add_argument("--max_progress_frac", type=float, default=0.80)
    ap.add_argument("--max_invalid_actions", type=int, default=10)
    ap.add_argument("--downtime_blocks_selection", action="store_true")
    ap.add_argument("--task_view_radius", type=float, default=4.0)
    ap.add_argument("--robot_comm_radius", type=float, default=4.0)
    ap.add_argument("--max_candidate_tasks", type=int, default=12)
    ap.add_argument("--collision_penalty", type=float, default=2.0)
    ap.add_argument("--idle_penalty", type=float, default=0.05)

    args = ap.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()

