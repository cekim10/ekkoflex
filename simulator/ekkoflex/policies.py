from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-12


@dataclass
class PolicyUpdate:
    episode: int
    entropy: float
    kl: float
    best_fixed_action_gap: float
    probs: np.ndarray

    @property
    def nash_regret_proxy(self) -> float:
        # Backward-compatible alias for older plotting paths.
        return self.best_fixed_action_gap


@dataclass
class ActionObs:
    action_idx: int
    cost: float
    prob: float


def entropy(probs: np.ndarray) -> float:
    p = np.clip(probs.astype(float), EPS, 1.0)
    return float(-np.sum(p * np.log(p)))


def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p.astype(float), EPS, 1.0)
    q = np.clip(q.astype(float), EPS, 1.0)
    return float(np.sum(p * np.log(p / q)))


def robust_normalize(costs: np.ndarray) -> tuple[np.ndarray, float, float]:
    if costs.size == 0:
        return np.zeros(0, dtype=float), 0.0, 1.0
    lo = float(np.percentile(costs, 5))
    hi = float(np.percentile(costs, 95))
    den = max(EPS, hi - lo)
    if den <= EPS:
        return np.zeros_like(costs, dtype=float), lo, hi
    out = (costs - lo) / den
    return np.clip(out, 0.0, 1.0), lo, hi


class BasePolicy:
    def select(
        self,
        available_indices: np.ndarray,
        score_hint: np.ndarray,
        progress_hint: np.ndarray,
        congestion_hint: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, float, np.ndarray]:
        raise NotImplementedError

    def observe(self, action_idx: int, cost: float, prob: float) -> None:
        raise NotImplementedError

    def maybe_update(self) -> PolicyUpdate | None:
        raise NotImplementedError

    def set_loss_scale(self, scale: tuple[float, float] | None) -> None:
        del scale


class Exp3Policy(BasePolicy):
    def __init__(
        self,
        n_actions: int,
        gamma: float,
        window: int,
        eta: float = 0.1,
        decay_on: bool = False,
        gamma_decay: float = 1.0,
        gamma_min: float = 0.01,
        score_mix: float = 0.0,
        score_temp: float = 200.0,
        cost_clip_ms: float = 5000.0,
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.window = window
        self.eta = eta
        self.decay_on = decay_on
        self.gamma_decay = gamma_decay
        self.gamma_min = gamma_min
        self.score_mix = score_mix
        self.score_temp = score_temp
        self.cost_clip_ms = max(EPS, float(cost_clip_ms))
        self.weights = np.ones(n_actions, dtype=float)
        self.probs = np.ones(n_actions, dtype=float) / n_actions
        self.prev_probs = self.probs.copy()
        self.history: list[ActionObs] = []
        self.episode = 0
        self.shared_loss_scale: tuple[float, float] | None = None

    def _normalize_probs(self) -> None:
        w = np.clip(self.weights, EPS, None)
        p = w / w.sum()
        self.probs = (1.0 - self.gamma) * p + self.gamma / self.n_actions
        self.probs = np.clip(self.probs, EPS, 1.0)
        self.probs = self.probs / self.probs.sum()

    def select(
        self,
        available_indices: np.ndarray,
        score_hint: np.ndarray,
        progress_hint: np.ndarray,
        congestion_hint: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, float, np.ndarray]:
        del progress_hint, congestion_hint
        if available_indices.size == 0:
            raise ValueError("no available actions")
        p_learned_sub = self.probs[available_indices]
        p_learned_sub = np.clip(p_learned_sub, EPS, 1.0)
        p_learned_sub = p_learned_sub / p_learned_sub.sum()

        p_sub = p_learned_sub
        if self.score_mix > 0.0 and score_hint.size == available_indices.size:
            centered = score_hint.astype(float) - float(np.min(score_hint))
            logits = -centered / max(self.score_temp, EPS)
            logits = np.clip(logits, -700.0, 700.0)
            q_sub = np.exp(logits)
            q_sub = np.clip(q_sub, EPS, None)
            q_sub = q_sub / q_sub.sum()
            p_sub = (1.0 - self.score_mix) * p_learned_sub + self.score_mix * q_sub
            p_sub = np.clip(p_sub, EPS, 1.0)
            p_sub = p_sub / p_sub.sum()

        if np.any(np.isnan(p_sub)) or abs(float(p_sub.sum()) - 1.0) > 1e-6:
            raise ValueError("invalid routing probabilities in Exp3Policy.select")
        pick = int(rng.choice(np.arange(available_indices.size), p=p_sub))
        action_idx = int(available_indices[pick])
        return action_idx, float(p_sub[pick]), p_sub

    def observe(self, action_idx: int, cost: float, prob: float) -> None:
        if np.isnan(cost):
            return
        self.history.append(ActionObs(action_idx=action_idx, cost=float(cost), prob=float(max(prob, EPS))))

    def set_loss_scale(self, scale: tuple[float, float] | None) -> None:
        self.shared_loss_scale = scale

    def maybe_update(self) -> PolicyUpdate | None:
        if len(self.history) < self.window or (len(self.history) % self.window) != 0:
            return None

        window_obs = self.history[-self.window :]
        n = len(window_obs)

        obs_costs = np.array([o.cost for o in window_obs], dtype=float)
        obs_costs = np.clip(obs_costs, 0.0, self.cost_clip_ms)
        if self.shared_loss_scale is not None:
            lo, hi = self.shared_loss_scale
            den = max(EPS, hi - lo)
            losses = np.clip((obs_costs - lo) / den, 0.0, 1.0)
        else:
            losses, _, _ = robust_normalize(obs_costs)

        # Unbiased importance-weighted loss estimator.
        est = np.zeros(self.n_actions, dtype=float)
        for ob, loss in zip(window_obs, losses):
            est[ob.action_idx] += float(loss) / max(ob.prob, EPS)
        est /= float(max(1, n))

        current_probs = self.probs.copy()
        exp_cost_pi = float(np.dot(current_probs, est))
        best_fixed = float(np.min(est))
        regret = max(0.0, exp_cost_pi - best_fixed)

        self.weights *= np.exp(-self.eta * est)
        self._normalize_probs()

        ent = entropy(self.probs)
        kld = kl_div(self.probs, self.prev_probs)
        self.prev_probs = self.probs.copy()

        self.episode += 1
        if self.decay_on:
            self.gamma = max(self.gamma_min, self.gamma * self.gamma_decay)
        return PolicyUpdate(
            episode=self.episode,
            entropy=ent,
            kl=kld,
            best_fixed_action_gap=regret,
            probs=self.probs.copy(),
        )


class DeterministicPolicy(BasePolicy):
    def __init__(self, n_actions: int, mode: str, window: int) -> None:
        self.n_actions = n_actions
        self.mode = mode  # greedy_progress|least_congested|static_score|po2
        self.window = window
        self.history: list[ActionObs] = []
        self.probs = np.ones(n_actions, dtype=float) / n_actions
        self.prev_probs = self.probs.copy()
        self.episode = 0

    def _argmin_tie_uniform(self, values: np.ndarray, rng: np.random.Generator) -> int:
        m = np.min(values)
        idx = np.where(np.isclose(values, m))[0]
        return int(rng.choice(idx))

    def _argmax_tie_uniform(self, values: np.ndarray, rng: np.random.Generator) -> int:
        m = np.max(values)
        idx = np.where(np.isclose(values, m))[0]
        return int(rng.choice(idx))

    def select(
        self,
        available_indices: np.ndarray,
        score_hint: np.ndarray,
        progress_hint: np.ndarray,
        congestion_hint: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, float, np.ndarray]:
        if available_indices.size == 0:
            raise ValueError("no available actions")

        if self.mode == "greedy_progress":
            local = self._argmax_tie_uniform(progress_hint, rng)
        elif self.mode == "least_congested":
            local = self._argmin_tie_uniform(congestion_hint, rng)
        elif self.mode == "po2":
            # Power-of-two choices: sample two candidates, keep the less congested one.
            if available_indices.size == 1:
                local = 0
            else:
                a, b = rng.choice(available_indices.size, size=2, replace=False)
                local = int(a) if congestion_hint[a] <= congestion_hint[b] else int(b)
        else:
            local = self._argmin_tie_uniform(score_hint, rng)

        action_idx = int(available_indices[local])
        p_sub = np.zeros(available_indices.size, dtype=float)
        p_sub[local] = 1.0
        if np.any(np.isnan(p_sub)) or abs(float(p_sub.sum()) - 1.0) > 1e-6:
            raise ValueError("invalid deterministic probabilities in DeterministicPolicy.select")

        self.probs = np.zeros(self.n_actions, dtype=float)
        self.probs[action_idx] = 1.0

        return action_idx, 1.0, p_sub

    def observe(self, action_idx: int, cost: float, prob: float) -> None:
        if np.isnan(cost):
            return
        self.history.append(ActionObs(action_idx=action_idx, cost=float(cost), prob=float(max(prob, EPS))))

    def maybe_update(self) -> PolicyUpdate | None:
        if len(self.history) < self.window or (len(self.history) % self.window) != 0:
            return None

        window_obs = self.history[-self.window :]
        est = np.full(self.n_actions, np.nan, dtype=float)
        for a in range(self.n_actions):
            vals = [o.cost for o in window_obs if o.action_idx == a]
            if vals:
                est[a] = float(np.mean(vals))

        all_vals = [o.cost for o in window_obs]
        fallback = float(np.mean(all_vals)) if all_vals else 0.0
        est = np.where(np.isnan(est), fallback, est)

        exp_cost_pi = float(np.dot(self.probs, est))
        best_fixed = float(np.min(est))
        regret = max(0.0, exp_cost_pi - best_fixed)

        ent = entropy(self.probs)
        kld = kl_div(self.probs, self.prev_probs)
        self.prev_probs = self.probs.copy()

        self.episode += 1
        return PolicyUpdate(
            episode=self.episode,
            entropy=ent,
            kl=kld,
            best_fixed_action_gap=regret,
            probs=self.probs.copy(),
        )
