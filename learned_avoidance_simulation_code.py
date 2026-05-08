"""
Simulation code for Topper, A., Ben-Oren, Y., & Kolodny, O. (2026). 
Allopatric coevolution: migratory predators may facilitate mimicry between 
geographically non-overlapping species. PNAS.
This script implements the computational model described in SI Appendix 1.1.3.
It includes functions for running the simulation scenarios reported in SI Appendix 1.1.4,
generating results in the form of csv files.

Primary code development: Akiva Topper (akiva.topper (at) gmail.com)

Two-patch Mullerian mimicry ABM with learned predator avoidance, seasonal migration, and cognitive-load penalties.
This implementation is designed to be:
- Comparable to the previous model where processes overlap:
  * Random encounters: predator and prey are sampled uniformly with replacement among the currently alive sets.
  * Immediate removal of dead prey.
  * Fixed population size via reproduction: offspring are sampled uniformly with replacement from surviving prey.
  * Mutation: when it occurs, a trait is re-drawn uniformly from the full trait set (may match the parent's state).

- Efficient for many trials:
  * Uses NumPy RNG with per-trial seeds (safe for threads/processes).
  * Keeps prey in compact arrays with swap-delete for O(1) removals.
  * Implements memory decay lazily to avoid O(components) work per encounter.

Model specifics (new model):
- Two allopatric prey populations (patch 1, patch 2).
- Local predators in each patch (fixed counts).
- Migratory predators move between patches across seasons within a generation.
- Predator avoidance is learned within each generation and resets to naive at the start of each generation.
- Only prey die upon attacks; predators always survive.
- Encounters per patch-season are proportional to the number of active predators in that patch-season.
- Predator memory:
    * Avoidance vector a over signal components:
        - 10 color components
        - +3 pattern components if pat=True
    * Learning requires an initial attack on a component (tracked with a learned flag u).
    * After a component is learned, every subsequent encounter with that component (attack or not)
      increments avoidance by the same amount eta (capped at 1).
    * Forgetting is encounter-driven: when a predator participates in an encounter, all non-encountered
      components decay multiplicatively by mem_decay.

- Predator discrimination:
    * A cognitive-load penalty reduces effective discrimination as load increases.
      Load is the count of components with u_k==1 and a_k >= cog_load.
    * Two options:
        - Option A: linear penalty
        - Option B: exponential penalty

Output:
- One row per trial, matching the format of your example results CSV.
- If pat=False, pattern-related columns are omitted (Pattern_sharing, Mimicry_pattern_1, Mimicry_pattern_2).

Key timing controls:
- t_birth_1, t_birth_2: when each patch first exists (prey are initialized then). If inactive, ecology is skipped.
- t_before_1, t_before_2: when each patch is eligible for true migration/coupling. Before coupling, migrants can act
  as "residents" to keep per-patch predation pressure constant, but they do not move between patches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import csv
import os
import argparse
import concurrent.futures as cf
import json

import numpy as np


# -----------------------------
# Parameters
# -----------------------------

@dataclass(frozen=True)
class SimParams:
    # Population sizes (fixed each generation)
    n_l_predators: int                 # local predators in EACH community
    n_prey: int                        # prey individuals in EACH community
    n_m_predators: int                 # migratory predators (single pool)

    # Prey evolution (prey only)
    mut: float                         # mutation probability (applies independently to color and pattern)

    # Timing: migration opening (not patch existence)
    t_before_1: int                    # generations before patch 1 is eligible for true migration/coupling
    t_before_2: int                    # generations before patch 2 is eligible for true migration/coupling
    t_max: int                         # generations per trial

    # Seasonality
    n_season: int                      # seasons within each generation

    # Encounters
    interactions: float                # encounters per ACTIVE predator per season

    # Signals
    pat: bool = True

    # Mortality
    cost_of_encounter: float = 1.0

    # Learning / memory
    eta: float = 0.2
    mem_decay: float = 0.9

    # Discrimination / cognition
    cog_load: float = 0.5
    load_penalty: Tuple[str, float] = ("A", 0.05)  # ("A", beta) or ("B", beta)
    d_min: float = 0.0

    # Migration schedule (start-of-generation placement when coupled)
    mig_scheme: str = "split"          # "alternate" or "split"

    # "Signal established" criterion
    establish_threshold: float = 0.5

    t_birth_1: int = 0
    t_birth_2: int = 0

    # Logging
    log: int = 0                       # log every Nth trial (0 disables)


# -----------------------------
# Output schema (matches your example CSV)
# -----------------------------

def output_columns(pat: bool) -> List[str]:
    cols = [
        "Trial.number",
        "Signal_established_in_community_1",
        "Signal_established_in_community_2",
        "Color_sharing",
    ]
    if pat:
        cols.append("Pattern_sharing")

    cols.append("Mimicry_color_1")
    if pat:
        cols.append("Mimicry_pattern_1")

    cols.append("Mimicry_color_2")
    if pat:
        cols.append("Mimicry_pattern_2")

    cols.extend([
        "Mimicry_color_pattern_1",
        "Mimicry_color_pattern_2",
    ])
    return cols


# -----------------------------
# Helper utilities
# -----------------------------

INF_TIME = 2**31 - 1


class DecayCache:
    __slots__ = ("mem_decay", "pows")

    def __init__(self, mem_decay: float):
        self.mem_decay = float(mem_decay)
        self.pows = [1.0]

    def pow(self, dt: int) -> float:
        if dt < 0:
            raise ValueError("dt must be >= 0")
        while dt >= len(self.pows):
            self.pows.append(self.pows[-1] * self.mem_decay)
        return self.pows[dt]


def _effective_discrim(load: int, penalty_type: str, beta: float, d_min: float) -> float:
    if penalty_type == "A":
        g = 1.0 - beta * load
        if g < 0.0:
            g = 0.0
        d_eff = g
        if d_eff < d_min:
            d_eff = d_min
        return d_eff

    return d_min + (1 - d_min) * math.exp(-beta * load)


def _expiry_steps(value: float, threshold: float, mem_decay: float) -> int:
    if value <= 0.0 or value < threshold:
        return INF_TIME
    if mem_decay >= 1.0:
        return INF_TIME

    ratio = math.log(threshold / value) / math.log(mem_decay)  # log(mem_decay)<0
    m = int(math.floor(ratio)) + 1
    if m < 1:
        m = 1
    return m


def _encounters_for_patch_season(interactions_per_pred: float, n_active_pred: int) -> int:
    return int(round(interactions_per_pred * n_active_pred))


# -----------------------------
# Core simulation (one trial)
# -----------------------------

def simulate_trial(params: SimParams, seed: int, log_file: Optional[str] = None) -> Dict[str, float]:
    rng = np.random.default_rng(seed)

    NUM_COLORS = 10
    NUM_PATTERNS = 3 if params.pat else 0
    NUM_COMP = NUM_COLORS + NUM_PATTERNS

    penalty_type = params.load_penalty[0].upper()
    beta = float(params.load_penalty[1])
    if penalty_type not in ("A", "B"):
        raise ValueError("load_penalty must be ('A', beta) or ('B', beta).")

    decay_cache = DecayCache(params.mem_decay)

    # (B) Patch existence is controlled by t_birth_* (prey created on birth)
    prey_c1: Optional[np.ndarray] = None
    prey_c2: Optional[np.ndarray] = None
    prey_p1: Optional[np.ndarray] = None
    prey_p2: Optional[np.ndarray] = None
    alive1 = 0
    alive2 = 0

    num_local_predators = params.n_l_predators
    num_migratory_predators = params.n_m_predators

    avoid_base_local1 = np.zeros((num_local_predators, NUM_COMP), dtype=np.float32)
    avoid_base_local2 = np.zeros((num_local_predators, NUM_COMP), dtype=np.float32)
    last_touch_local1 = np.zeros((num_local_predators, NUM_COMP), dtype=np.int32)
    last_touch_local2 = np.zeros((num_local_predators, NUM_COMP), dtype=np.int32)
    learned_local1 = np.zeros((num_local_predators, NUM_COMP), dtype=bool)
    learned_local2 = np.zeros((num_local_predators, NUM_COMP), dtype=bool)
    expiry_time_local1 = np.full((num_local_predators, NUM_COMP), INF_TIME, dtype=np.int32)
    expiry_time_local2 = np.full((num_local_predators, NUM_COMP), INF_TIME, dtype=np.int32)
    cognitive_load_local1 = np.zeros(num_local_predators, dtype=np.int16)
    cognitive_load_local2 = np.zeros(num_local_predators, dtype=np.int16)
    encounter_count_local1 = np.zeros(num_local_predators, dtype=np.int32)
    encounter_count_local2 = np.zeros(num_local_predators, dtype=np.int32)

    avoid_base_migrant = np.zeros((num_migratory_predators, NUM_COMP), dtype=np.float32)
    last_touch_migrant = np.zeros((num_migratory_predators, NUM_COMP), dtype=np.int32)
    learned_migrant = np.zeros((num_migratory_predators, NUM_COMP), dtype=bool)
    expiry_time_migrant = np.full((num_migratory_predators, NUM_COMP), INF_TIME, dtype=np.int32)
    cognitive_load_migrant = np.zeros(num_migratory_predators, dtype=np.int16)
    encounter_count_migrant = np.zeros(num_migratory_predators, dtype=np.int32)

    # (C) Replace bonus_local_* with migrant_active mask + resident assignment pre-coupling
    migrant_patch = np.zeros(num_migratory_predators, dtype=np.int8)     # 0 or 1
    migrant_active = np.zeros(num_migratory_predators, dtype=bool)       # active this generation
    half = num_migratory_predators // 2

    first_coupled_gen = max(params.t_birth_1, params.t_birth_2, params.t_before_1, params.t_before_2)

    if params.t_birth_1 < params.t_birth_2:
        head_start_patch = 0
    elif params.t_birth_2 < params.t_birth_1:
        head_start_patch = 1
    else:
        head_start_patch = 0 if params.t_before_1 <= params.t_before_2 else 1

    def assign_migrants_start_of_generation(active1: bool, active2: bool, coupled: bool, gen: int) -> None:
        migrant_active.fill(False)
        if num_migratory_predators == 0:
            return

        if coupled:
            migrant_active[:] = True
            scheme = params.mig_scheme.lower()
            if scheme == "split":
                perm = rng.permutation(num_migratory_predators)
                migrant_patch[perm[:half]] = 0
                migrant_patch[perm[half:]] = 1
            elif scheme == "alternate":
                offset = gen - first_coupled_gen
                target = head_start_patch if (offset % 2) == 0 else (1 - head_start_patch)
                migrant_patch.fill(target)
            else:
                raise ValueError("mig_scheme must be 'split' or 'alternate'.")
            return

        # Not coupled yet: migrants act as residents (no cross-patch movement)
        if active1 and active2:
            n_use = 2 * half
            if n_use > 0:
                migrant_active[:n_use] = True
                migrant_patch[:half] = 0
                migrant_patch[half:n_use] = 1
        elif active1 and not active2:
            if half > 0:
                migrant_active[:half] = True
                migrant_patch[:half] = 0
        elif active2 and not active1:
            if half > 0:
                migrant_active[:half] = True
                migrant_patch[:half] = 1

    def move_migrants_between_seasons(coupled: bool) -> None:
        if not coupled or num_migratory_predators == 0:
            return
        migrant_patch[migrant_active] = 1 - migrant_patch[migrant_active]

    def process_expirations(exp_arr: np.ndarray, load_arr: np.ndarray, pred_idx: int, current_time: int) -> None:
        row = exp_arr[pred_idx]
        while True:
            m = int(row.min())
            if m == INF_TIME or m > current_time:
                break
            mask = (row == m)
            n_exp = int(mask.sum())
            if n_exp:
                row[mask] = INF_TIME
                load_arr[pred_idx] -= n_exp

    def predator_encounter(
        a_base: np.ndarray,
        t_last: np.ndarray,
        learned: np.ndarray,
        exp_arr: np.ndarray,
        load_arr: np.ndarray,
        time_arr: np.ndarray,
        pred_idx: int,
        comps: Tuple[int, ...],
        did_attack: bool,
    ) -> None:
        current_time = int(time_arr[pred_idx])
        process_expirations(exp_arr, load_arr, pred_idx, current_time)
        next_time = current_time + 1

        for k in comps:
            dt = current_time - int(t_last[pred_idx, k])
            if dt < 0:
                dt = 0
            v = float(a_base[pred_idx, k]) * decay_cache.pow(dt)

            if did_attack:
                learned[pred_idx, k] = True
                v_new = v + params.eta
            else:
                v_new = v + params.eta if learned[pred_idx, k] else v

            if v_new > 1.0:
                v_new = 1.0

            a_base[pred_idx, k] = v_new
            t_last[pred_idx, k] = next_time

            was_loaded = (exp_arr[pred_idx, k] != INF_TIME)
            if learned[pred_idx, k] and v_new >= params.cog_load:
                m_steps = _expiry_steps(v_new, params.cog_load, params.mem_decay)
                if m_steps == INF_TIME:
                    exp_arr[pred_idx, k] = INF_TIME
                    if not was_loaded:
                        load_arr[pred_idx] += 1
                else:
                    exp_arr[pred_idx, k] = next_time + m_steps
                    if not was_loaded:
                        load_arr[pred_idx] += 1
            else:
                exp_arr[pred_idx, k] = INF_TIME
                if was_loaded:
                    load_arr[pred_idx] -= 1

        time_arr[pred_idx] = next_time

    def current_component_value(
        a_base: np.ndarray,
        t_last: np.ndarray,
        time_arr: np.ndarray,
        pred_idx: int,
        comp: int,
    ) -> float:
        current_time = int(time_arr[pred_idx])
        dt = current_time - int(t_last[pred_idx, comp])
        if dt < 0:
            dt = 0
        return float(a_base[pred_idx, comp]) * decay_cache.pow(dt)

    # ---- Main loop over generations ----
    for gen in range(params.t_max):
        # (B) Patch active flags + coupling flag
        active1 = gen >= params.t_birth_1
        active2 = gen >= params.t_birth_2
        mig_open1 = active1 and (gen >= params.t_before_1)
        mig_open2 = active2 and (gen >= params.t_before_2)
        coupled = mig_open1 and mig_open2

        # Create patches at birth
        if active1 and prey_c1 is None:
            prey_c1 = rng.integers(0, NUM_COLORS, size=params.n_prey, dtype=np.int16)
            if params.pat:
                prey_p1 = rng.integers(0, NUM_PATTERNS, size=params.n_prey, dtype=np.int16)
            alive1 = params.n_prey

        if active2 and prey_c2 is None:
            prey_c2 = rng.integers(0, NUM_COLORS, size=params.n_prey, dtype=np.int16)
            if params.pat:
                prey_p2 = rng.integers(0, NUM_PATTERNS, size=params.n_prey, dtype=np.int16)
            alive2 = params.n_prey

        # Reset predator states each generation (naive each gen)
        avoid_base_local1.fill(0.0); avoid_base_local2.fill(0.0); avoid_base_migrant.fill(0.0)
        last_touch_local1.fill(0);   last_touch_local2.fill(0);   last_touch_migrant.fill(0)
        learned_local1.fill(False);  learned_local2.fill(False);  learned_migrant.fill(False)
        expiry_time_local1.fill(INF_TIME); expiry_time_local2.fill(INF_TIME); expiry_time_migrant.fill(INF_TIME)
        cognitive_load_local1.fill(0); cognitive_load_local2.fill(0); cognitive_load_migrant.fill(0)
        encounter_count_local1.fill(0); encounter_count_local2.fill(0); encounter_count_migrant.fill(0)

        assign_migrants_start_of_generation(active1, active2, coupled, gen)

        if num_migratory_predators > 0 and log_file is not None:
            start_n0 = int((migrant_active & (migrant_patch == 0)).sum())
            start_n1 = int((migrant_active & (migrant_patch == 1)).sum())
        else:
            start_n0 = 0
            start_n1 = 0

        for season in range(params.n_season):
            if season > 0:
                move_migrants_between_seasons(coupled)

            if num_migratory_predators > 0:
                mig_ids_0 = np.nonzero(migrant_active & (migrant_patch == 0))[0] if active1 else np.empty(0, dtype=np.int32)
                mig_ids_1 = np.nonzero(migrant_active & (migrant_patch == 1))[0] if active2 else np.empty(0, dtype=np.int32)
            else:
                mig_ids_0 = np.empty(0, dtype=np.int32)
                mig_ids_1 = np.empty(0, dtype=np.int32)

            # ---- Patch 1 encounters (skip if inactive) ----
            if active1 and prey_c1 is not None and alive1 > 0:
                n_active_0 = num_local_predators + int(mig_ids_0.size)
                E0 = _encounters_for_patch_season(params.interactions, n_active_0)

                for _ in range(E0):
                    if alive1 <= 0:
                        break

                    pick = int(rng.integers(0, n_active_0))
                    if pick < num_local_predators:
                        group = "L1"
                        pid = pick
                    else:
                        group = "M"
                        pid = int(mig_ids_0[pick - num_local_predators])

                    prey_idx = int(rng.integers(0, alive1))
                    c = int(prey_c1[prey_idx])
                    if params.pat:
                        assert prey_p1 is not None
                        p = int(prey_p1[prey_idx])
                        comps = (c, 10 + p)
                    else:
                        comps = (c,)

                    if group == "L1":
                        current_time = int(encounter_count_local1[pid])
                        process_expirations(expiry_time_local1, cognitive_load_local1, pid, current_time)
                        load = int(cognitive_load_local1[pid])
                        d_eff = _effective_discrim(load, penalty_type, beta, params.d_min)

                        if params.pat:
                            vc = current_component_value(avoid_base_local1, last_touch_local1, encounter_count_local1, pid, comps[0])
                            vp = current_component_value(avoid_base_local1, last_touch_local1, encounter_count_local1, pid, comps[1])
                            p_attack = (1.0 - d_eff * vc) * (1.0 - d_eff * vp)
                        else:
                            vc = current_component_value(avoid_base_local1, last_touch_local1, encounter_count_local1, pid, comps[0])
                            p_attack = 1.0 - d_eff * vc

                        p_attack = min(1.0, max(0.0, p_attack))
                        did_attack = (rng.random() < p_attack)

                        predator_encounter(
                            avoid_base_local1, last_touch_local1, learned_local1,
                            expiry_time_local1, cognitive_load_local1, encounter_count_local1,
                            pid, comps, did_attack
                        )
                    else:
                        current_time = int(encounter_count_migrant[pid])
                        process_expirations(expiry_time_migrant, cognitive_load_migrant, pid, current_time)
                        load = int(cognitive_load_migrant[pid])
                        d_eff = _effective_discrim(load, penalty_type, beta, params.d_min)

                        if params.pat:
                            vc = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[0])
                            vp = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[1])
                            p_attack = (1.0 - d_eff * vc) * (1.0 - d_eff * vp)
                        else:
                            vc = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[0])
                            p_attack = 1.0 - d_eff * vc

                        p_attack = min(1.0, max(0.0, p_attack))
                        did_attack = (rng.random() < p_attack)

                        predator_encounter(
                            avoid_base_migrant, last_touch_migrant, learned_migrant,
                            expiry_time_migrant, cognitive_load_migrant, encounter_count_migrant,
                            pid, comps, did_attack
                        )

                    if did_attack and (rng.random() < params.cost_of_encounter):
                        last = alive1 - 1
                        prey_c1[prey_idx] = prey_c1[last]
                        if params.pat:
                            assert prey_p1 is not None
                            prey_p1[prey_idx] = prey_p1[last]
                        alive1 -= 1

            # ---- Patch 2 encounters (skip if inactive) ----
            if active2 and prey_c2 is not None and alive2 > 0:
                n_active_1 = num_local_predators + int(mig_ids_1.size)
                E1 = _encounters_for_patch_season(params.interactions, n_active_1)

                for _ in range(E1):
                    if alive2 <= 0:
                        break

                    pick = int(rng.integers(0, n_active_1))
                    if pick < num_local_predators:
                        group = "L2"
                        pid = pick
                    else:
                        group = "M"
                        pid = int(mig_ids_1[pick - num_local_predators])

                    prey_idx = int(rng.integers(0, alive2))
                    c = int(prey_c2[prey_idx])
                    if params.pat:
                        assert prey_p2 is not None
                        p = int(prey_p2[prey_idx])
                        comps = (c, 10 + p)
                    else:
                        comps = (c,)

                    if group == "L2":
                        current_time = int(encounter_count_local2[pid])
                        process_expirations(expiry_time_local2, cognitive_load_local2, pid, current_time)
                        load = int(cognitive_load_local2[pid])
                        d_eff = _effective_discrim(load, penalty_type, beta, params.d_min)

                        if params.pat:
                            vc = current_component_value(avoid_base_local2, last_touch_local2, encounter_count_local2, pid, comps[0])
                            vp = current_component_value(avoid_base_local2, last_touch_local2, encounter_count_local2, pid, comps[1])
                            p_attack = (1.0 - d_eff * vc) * (1.0 - d_eff * vp)
                        else:
                            vc = current_component_value(avoid_base_local2, last_touch_local2, encounter_count_local2, pid, comps[0])
                            p_attack = 1.0 - d_eff * vc

                        p_attack = min(1.0, max(0.0, p_attack))
                        did_attack = (rng.random() < p_attack)

                        predator_encounter(
                            avoid_base_local2, last_touch_local2, learned_local2,
                            expiry_time_local2, cognitive_load_local2, encounter_count_local2,
                            pid, comps, did_attack
                        )
                    else:
                        current_time = int(encounter_count_migrant[pid])
                        process_expirations(expiry_time_migrant, cognitive_load_migrant, pid, current_time)
                        load = int(cognitive_load_migrant[pid])
                        d_eff = _effective_discrim(load, penalty_type, beta, params.d_min)

                        if params.pat:
                            vc = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[0])
                            vp = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[1])
                            p_attack = (1.0 - d_eff * vc) * (1.0 - d_eff * vp)
                        else:
                            vc = current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, comps[0])
                            p_attack = 1.0 - d_eff * vc

                        p_attack = min(1.0, max(0.0, p_attack))
                        did_attack = (rng.random() < p_attack)

                        predator_encounter(
                            avoid_base_migrant, last_touch_migrant, learned_migrant,
                            expiry_time_migrant, cognitive_load_migrant, encounter_count_migrant,
                            pid, comps, did_attack
                        )

                    if did_attack and (rng.random() < params.cost_of_encounter):
                        last = alive2 - 1
                        prey_c2[prey_idx] = prey_c2[last]
                        if params.pat:
                            assert prey_p2 is not None
                            prey_p2[prey_idx] = prey_p2[last]
                        alive2 -= 1

            if (active1 and alive1 <= 0) or (active2 and alive2 <= 0):
                break

        # --- Per-generation logging (before reproduction) in JSON lines format ---
        if log_file is not None:
            # Ensure log directory exists before writing (handles cases where logs are written to a new directory per trial)
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            # On first generation overwrite existing file, otherwise append
            mode = "w" if gen == 0 else "a"
            with open(log_file, mode) as lf:
                gen_log = {
                    "generation": int(gen),
                    "alive1": int(alive1),
                    "alive2": int(alive2),
                }

                # Prey color counts
                c_counts1 = [0] * NUM_COLORS
                c_counts2 = [0] * NUM_COLORS

                if active1 and (prey_c1 is not None) and alive1 > 0:
                    c_counts1 = np.bincount(prey_c1[:alive1], minlength=NUM_COLORS).tolist()

                if active2 and (prey_c2 is not None) and alive2 > 0:
                    c_counts2 = np.bincount(prey_c2[:alive2], minlength=NUM_COLORS).tolist()

                gen_log["prey_color_counts_patch1"] = c_counts1
                gen_log["prey_color_counts_patch2"] = c_counts2

                # Prey pattern counts (if present)
                if params.pat:
                    p_counts1 = [0] * NUM_PATTERNS
                    p_counts2 = [0] * NUM_PATTERNS

                    if params.pat:
                        if active1 and (prey_p1 is not None) and alive1 > 0:
                            p_counts1 = np.bincount(prey_p1[:alive1], minlength=NUM_PATTERNS).tolist()
                        if active2 and (prey_p2 is not None) and alive2 > 0:
                            p_counts2 = np.bincount(prey_p2[:alive2], minlength=NUM_PATTERNS).tolist()

                    gen_log["prey_pattern_counts_patch1"] = p_counts1
                    gen_log["prey_pattern_counts_patch2"] = p_counts2

                # Predator avoidance summary: average avoidance across predators per component
                # Local patch 1 averages
                if num_local_predators > 0:
                    arr = np.zeros((num_local_predators, NUM_COMP), dtype=np.float64)
                    for pid in range(num_local_predators):
                        arr[pid, :] = [current_component_value(avoid_base_local1, last_touch_local1, encounter_count_local1, pid, k) for k in range(NUM_COMP)]
                    mean_vals = np.mean(arr, axis=0).tolist()
                    avg_load = float(np.mean(cognitive_load_local1))
                else:
                    mean_vals = [0.0] * NUM_COMP
                    avg_load = 0.0
                gen_log["local1_pred_avg"] = {"comp_means": mean_vals, "avg_load": avg_load, "active_pred_count": int(num_local_predators)}

                # Local patch 2 averages
                if num_local_predators > 0:
                    arr = np.zeros((num_local_predators, NUM_COMP), dtype=np.float64)
                    for pid in range(num_local_predators):
                        arr[pid, :] = [current_component_value(avoid_base_local2, last_touch_local2, encounter_count_local2, pid, k) for k in range(NUM_COMP)]
                    mean_vals = np.mean(arr, axis=0).tolist()
                    avg_load = float(np.mean(cognitive_load_local2))
                else:
                    mean_vals = [0.0] * NUM_COMP
                    avg_load = 0.0
                gen_log["local2_pred_avg"] = {"comp_means": mean_vals, "avg_load": avg_load, "active_pred_count": int(num_local_predators)}

                # Migrant predators averages and patch distribution
                if num_migratory_predators > 0:
                    arr = np.zeros((num_migratory_predators, NUM_COMP), dtype=np.float64)
                    for pid in range(num_migratory_predators):
                        arr[pid, :] = [current_component_value(avoid_base_migrant, last_touch_migrant, encounter_count_migrant, pid, k) for k in range(NUM_COMP)]
                    mean_vals = np.mean(arr, axis=0).tolist()
                    avg_load = float(np.mean(cognitive_load_migrant))
                    n0 = int((migrant_patch == 0).sum())
                    n1 = int((migrant_patch == 1).sum())
                else:
                    mean_vals = [0.0] * NUM_COMP
                    avg_load = 0.0
                    n0 = 0
                    n1 = 0
                gen_log["migrant_pred_avg"] = {"patch0_count": int(n0), "patch1_count": int(n1), "comp_means": mean_vals, "avg_load": avg_load, "active_pred_count": int(num_migratory_predators)}

                # Record the start-of-generation migrant placement (before seasonal moves).
                # These were captured earlier as start_n0/start_n1.
                gen_log["migrant_start"] = {"patch0_count": int(start_n0), "patch1_count": int(start_n1)}

                lf.write(json.dumps(gen_log) + "\n")

        if (active1 and alive1 <= 0) or (active2 and alive2 <= 0):
            break

        # --- Reproduction (skip if patch inactive) ---
        if active1 and prey_c1 is not None and alive1 > 0:
            parents = rng.integers(0, alive1, size=params.n_prey)
            new_c = prey_c1[parents].copy()
            if params.pat:
                assert prey_p1 is not None
                new_p = prey_p1[parents].copy()
            else:
                new_p = None

            mut_c = rng.random(params.n_prey) < params.mut
            if mut_c.any():
                new_c[mut_c] = rng.integers(0, NUM_COLORS, size=int(mut_c.sum()), dtype=np.int16)

            if params.pat:
                mut_p = rng.random(params.n_prey) < params.mut
                if mut_p.any():
                    assert new_p is not None
                    new_p[mut_p] = rng.integers(0, NUM_PATTERNS, size=int(mut_p.sum()), dtype=np.int16)

            prey_c1 = new_c
            prey_p1 = new_p
            alive1 = params.n_prey

        if active2 and prey_c2 is not None and alive2 > 0:
            parents = rng.integers(0, alive2, size=params.n_prey)
            new_c = prey_c2[parents].copy()
            if params.pat:
                assert prey_p2 is not None
                new_p = prey_p2[parents].copy()
            else:
                new_p = None

            mut_c = rng.random(params.n_prey) < params.mut
            if mut_c.any():
                new_c[mut_c] = rng.integers(0, NUM_COLORS, size=int(mut_c.sum()), dtype=np.int16)

            if params.pat:
                mut_p = rng.random(params.n_prey) < params.mut
                if mut_p.any():
                    assert new_p is not None
                    new_p[mut_p] = rng.integers(0, NUM_PATTERNS, size=int(mut_p.sum()), dtype=np.int16)

            prey_c2 = new_c
            prey_p2 = new_p
            alive2 = params.n_prey

    # -----------------------------
    # Summaries (end-of-run)
    # -----------------------------

    # If an active patch went extinct, output zeros
    if (prey_c1 is not None and alive1 <= 0) or (prey_c2 is not None and alive2 <= 0):
        out: Dict[str, float] = {
            "Trial.number": 0,
            "Signal_established_in_community_1": 0,
            "Signal_established_in_community_2": 0,
            "Color_sharing": 0,
            "Mimicry_color_1": 0.0,
            "Mimicry_color_2": 0.0,
            "Mimicry_color_pattern_1": 0.0,
            "Mimicry_color_pattern_2": 0.0,
        }
        if params.pat:
            out["Pattern_sharing"] = 0
            out["Mimicry_pattern_1"] = 0.0
            out["Mimicry_pattern_2"] = 0.0
        return out

    def summarize(prey_c: np.ndarray, prey_p: Optional[np.ndarray]) -> Tuple[int, float, int, float, int, float]:
        c_counts = np.bincount(prey_c, minlength=NUM_COLORS)
        mode_c = int(np.argmax(c_counts))
        pct_c = 100.0 * float(c_counts[mode_c]) / float(params.n_prey)

        if params.pat:
            assert prey_p is not None
            p_counts = np.bincount(prey_p, minlength=NUM_PATTERNS)
            mode_p = int(np.argmax(p_counts))
            pct_p = 100.0 * float(p_counts[mode_p]) / float(params.n_prey)

            joint = prey_c.astype(np.int32) * NUM_PATTERNS + prey_p.astype(np.int32)
            j_counts = np.bincount(joint, minlength=NUM_COLORS * NUM_PATTERNS)
            mode_j = int(np.argmax(j_counts))
            pct_j = 100.0 * float(j_counts[mode_j]) / float(params.n_prey)
        else:
            mode_p, pct_p = 0, 0.0
            mode_j, pct_j = mode_c, pct_c

        return mode_c, pct_c, mode_p, pct_p, mode_j, pct_j

    if prey_c1 is not None:
        mode_c1, pct_c1, mode_p1, pct_p1, mode_j1, pct_j1 = summarize(prey_c1, prey_p1)
        established_1 = int((pct_j1 / 100.0) >= params.establish_threshold)
    else:
        mode_c1, pct_c1, mode_p1, pct_p1, mode_j1, pct_j1 = 0, 0.0, 0, 0.0, 0, 0.0
        established_1 = 0

    if prey_c2 is not None:
        mode_c2, pct_c2, mode_p2, pct_p2, mode_j2, pct_j2 = summarize(prey_c2, prey_p2)
        established_2 = int((pct_j2 / 100.0) >= params.establish_threshold)
    else:
        mode_c2, pct_c2, mode_p2, pct_p2, mode_j2, pct_j2 = 0, 0.0, 0, 0.0, 0, 0.0
        established_2 = 0

    out: Dict[str, float] = {
        "Trial.number": 0,
        "Signal_established_in_community_1": established_1,
        "Signal_established_in_community_2": established_2,
        "Color_sharing": int((prey_c1 is not None) and (prey_c2 is not None) and (mode_c1 == mode_c2)),
        "Mimicry_color_1": pct_c1,
        "Mimicry_color_2": pct_c2,
        "Mimicry_color_pattern_1": pct_j1,
        "Mimicry_color_pattern_2": pct_j2,
    }
    if params.pat:
        out["Pattern_sharing"] = int((prey_c1 is not None) and (prey_c2 is not None) and (mode_p1 == mode_p2))
        out["Mimicry_pattern_1"] = pct_p1
        out["Mimicry_pattern_2"] = pct_p2

    return out


# -----------------------------
# Parallel execution and CSV export
# -----------------------------

def _trial_worker(args: Tuple[int, SimParams, int, Optional[str]]) -> Dict[str, float]:
    i, params, seed, log_base = args

    # Avoid modulo-by-zero when params.log == 0
    if log_base and params.log and (i % params.log == 0):
        base = log_base[:-4] if log_base.lower().endswith(".csv") else log_base
        log_file = f"{base}_trial_{i+1}_genlog.txt"
    else:
        log_file = None

    row = simulate_trial(params, seed, log_file)
    row["Trial.number"] = i + 1
    return row


def run_trials(
    params: SimParams,
    n_trials: int,
    base_seed: int = 0,
    n_workers: int = 1,
    use_processes: bool = True,
    log_base: Optional[str] = None,
) -> List[Dict[str, float]]:
    ss = np.random.SeedSequence(base_seed)
    child = ss.spawn(n_trials)
    seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in child]

    tasks = [(i, params, seeds[i], log_base) for i in range(n_trials)]

    if n_workers <= 1:
        return [_trial_worker(t) for t in tasks]

    Executor = cf.ProcessPoolExecutor if use_processes else cf.ThreadPoolExecutor
    results: List[Dict[str, float]] = [None] * n_trials  # type: ignore

    with Executor(max_workers=n_workers) as ex:
        chunksize = max(1, n_trials // max(1, (n_workers * 4)))
        for row in ex.map(_trial_worker, tasks, chunksize=chunksize):
            idx = int(row["Trial.number"]) - 1
            results[idx] = row
    return results


def write_results_csv(path: str, results: List[Dict[str, float]], pat: bool) -> None:
    if not results:
        raise ValueError("No results to write.")
    cols = output_columns(pat)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in results:
            w.writerow({k: row.get(k, "") for k in cols})


def _fmt(x: float) -> str:
    s = f"{x:g}"
    return s.replace(".", "p").replace("-", "m")


def build_param_filename(params: SimParams, *, n_trials: int, base_seed: int) -> str:
    penalty_type, beta = params.load_penalty[0].upper(), float(params.load_penalty[1])
    pat_tag = "PAT" if params.pat else "COL"

    return (
        f"RES_{pat_tag}"
        f"_lp_{params.n_l_predators}"
        f"_mp_{params.n_m_predators}"
        f"_prey_{params.n_prey}"
        f"_b1_{params.t_birth_1}"
        f"_b2_{params.t_birth_2}"
        f"_tb1_{params.t_before_1}"
        f"_tb2_{params.t_before_2}"
        f"_tmax_{params.t_max}"
        f"_cog_{_fmt(params.cog_load)}"
        f"_{penalty_type}{_fmt(beta)}"
        f"_mem_{_fmt(params.mem_decay)}"
        f"_eta_{_fmt(params.eta)}"
        f"_seed_{base_seed}"
        f"_trials_{n_trials}.csv"
    )


def resolve_out_path(args_out: Optional[str], params: SimParams, *, n_trials: int, base_seed: int) -> str:
    fname = build_param_filename(params, n_trials=n_trials, base_seed=base_seed)

    if not args_out:
        return fname

    if os.path.isdir(args_out):
        return os.path.join(args_out, fname)

    if args_out.endswith(os.sep) or args_out.endswith("/"):
        return os.path.join(args_out, fname)

    if args_out.lower().endswith(".csv"):
        base = args_out[:-4]
        return base + "_" + fname.replace("RES_", "")

    return args_out + "_" + fname.replace("RES_", "")


# -----------------------------
# CLI entrypoint
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run learned-avoidance Mullerian mimicry ABM trials.")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=120)
    parser.add_argument("--processes", action="store_true")

    parser.add_argument("--n-l-predators", type=int, default=80)
    parser.add_argument("--n-prey", type=int, default=3000)
    parser.add_argument("--mut", type=float, default=0.01)

    # (A) Patch birth (existence)
    parser.add_argument("--t-birth-1", type=int, default=0)
    parser.add_argument("--t-birth-2", type=int, default=0)

    # Migration opening (coupling eligibility)
    parser.add_argument("--t-before-1", type=int, default=0)
    parser.add_argument("--t-before-2", type=int, default=0)

    parser.add_argument("--t-max", type=int, default=8000)
    parser.add_argument("--n-season", type=int, default=4)
    parser.add_argument("--n-m-predators", type=int, default=40)

    parser.add_argument("--cog-load", type=float, default=0.3)

    parser.add_argument("--penalty-type", type=str, default="B", choices=["A", "B"])
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--d-min", type=float, default=0.0)

    parser.add_argument("--mem-decay", type=float, default=0.8)
    parser.add_argument("--eta", type=float, default=0.15)

    parser.add_argument("--interactions", type=float, default=4.0)
    parser.add_argument("--mig-scheme", type=str, choices=["alternate", "split"], default="split")
    parser.add_argument("--cost-of-encounter", type=float, default=0.9)

    parser.add_argument("--pat", action="store_true")
    parser.add_argument("--no-pat", action="store_true")

    parser.add_argument("--establish-threshold", type=float, default=0.5)
    parser.add_argument("--log", type=int, default=0)

    args = parser.parse_args()

    if args.no_pat:
        pat = False
    elif args.pat:
        pat = True
    else:
        pat = True

    params = SimParams(
        n_l_predators=args.n_l_predators,
        n_prey=args.n_prey,
        n_m_predators=args.n_m_predators,
        mut=args.mut,
        t_before_1=args.t_before_1,
        t_before_2=args.t_before_2,
        t_max=args.t_max,
        n_season=args.n_season,
        interactions=args.interactions,
        mig_scheme=args.mig_scheme,
        pat=pat,
        cost_of_encounter=args.cost_of_encounter,
        eta=args.eta,
        mem_decay=args.mem_decay,
        cog_load=args.cog_load,
        load_penalty=(args.penalty_type, args.beta),
        d_min=args.d_min,
        establish_threshold=args.establish_threshold,
        t_birth_1=args.t_birth_1,
        t_birth_2=args.t_birth_2,
        log=args.log,
    )

    out = resolve_out_path(args.out, params, n_trials=args.trials, base_seed=args.base_seed)
    log_base = out if args.log else None

    results = run_trials(
        params=params,
        n_trials=args.trials,
        base_seed=args.base_seed,
        n_workers=args.workers,
        use_processes=args.processes,
        log_base=log_base,
    )

    write_results_csv(out, results, pat=params.pat)
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
