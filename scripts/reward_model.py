#!/usr/bin/env python3
"""Evidence reward state for proactive information-gathering PPO rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


BROAD_REPEAT_KEYS = {"learning_preference", "learning_goal"}
BROAD_REPEAT_LABELS = {"学习偏好", "学习目标"}


@dataclass
class EvidenceRewardState:
    """Track hidden evidence already revealed in one episode."""

    covered_evidence_indices: set[int] = field(default_factory=set)
    reward_mode: str = "binary"
    repeated_penalty: float = -0.2
    no_evidence_penalty: float = -0.5
    evidence_items: list[dict[str, Any]] | None = None
    v2_repeat_penalty: float = 0.25
    v2_broad_repeat_penalty: float = 0.45

    def _item_by_index(self) -> dict[int, dict[str, Any]]:
        return {
            int(item["index"]): item
            for item in self.evidence_items or []
            if isinstance(item, dict) and isinstance(item.get("index"), int)
        }

    def _is_broad_repeat(self, index: int) -> bool:
        item = self._item_by_index().get(index, {})
        key = str(item.get("key", ""))
        label = str(item.get("label", item.get("slot_label", "")))
        return key in BROAD_REPEAT_KEYS or label in BROAD_REPEAT_LABELS

    def _shaped_v2_reward(self, new_indices: list[int], repeated_indices: list[int]) -> tuple[float, dict[str, float]]:
        if not new_indices and not repeated_indices:
            return self.no_evidence_penalty, {
                "new_evidence_reward": 0.0,
                "repeat_penalty": 0.0,
                "no_evidence_penalty": abs(self.no_evidence_penalty),
            }
        new_reward = 1.0 if new_indices else 0.0
        repeat_penalty = 0.0
        for index in repeated_indices:
            repeat_penalty += self.v2_broad_repeat_penalty if self._is_broad_repeat(index) else self.v2_repeat_penalty
        if new_indices:
            reward = max(-0.5, new_reward - repeat_penalty)
        else:
            reward = -repeat_penalty if repeat_penalty else self.no_evidence_penalty
        return round(reward, 4), {
            "new_evidence_reward": round(new_reward, 4),
            "repeat_penalty": round(repeat_penalty, 4),
            "no_evidence_penalty": 0.0,
        }

    def score(self, evidence_indices: Iterable[int]) -> dict[str, Any]:
        normalized = sorted({value for value in evidence_indices if isinstance(value, int) and value >= 0})
        new_indices = [value for value in normalized if value not in self.covered_evidence_indices]
        repeated_indices = [value for value in normalized if value in self.covered_evidence_indices]
        self.covered_evidence_indices.update(new_indices)
        binary_reward = 1 if new_indices else 0
        reward: float
        reward_components: dict[str, float] = {}
        if self.reward_mode == "binary":
            reward = float(binary_reward)
        elif self.reward_mode == "shaped":
            if new_indices:
                reward = 1.0
            elif repeated_indices:
                reward = self.repeated_penalty
            else:
                reward = self.no_evidence_penalty
        elif self.reward_mode == "shaped-v2":
            reward, reward_components = self._shaped_v2_reward(new_indices, repeated_indices)
        else:
            raise ValueError(f"unsupported reward_mode: {self.reward_mode}")
        result = {
            "reward": reward,
            "binary_reward": binary_reward,
            "evidence_indices": normalized,
            "new_evidence_indices": new_indices,
            "repeated_evidence_indices": repeated_indices,
            "covered_evidence_indices": sorted(self.covered_evidence_indices),
        }
        if reward_components:
            result["reward_components"] = reward_components
        return result


def score_turn(evidence_indices: Iterable[int], state: EvidenceRewardState) -> dict[str, Any]:
    return state.score(evidence_indices)


def summarize_episode_rewards(
    turns: list[dict[str, Any]],
    total_evidence_count: int,
    evidence_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    reward_sum = sum(float(turn.get("reward", 0.0)) for turn in turns)
    binary_reward_sum = sum(int(turn.get("binary_reward", turn.get("reward", 0))) for turn in turns)
    unique_evidence: set[int] = set()
    raw_unique_evidence: set[int] = set()
    for turn in turns:
        for value in turn.get("new_evidence_indices", []):
            if isinstance(value, int):
                unique_evidence.add(value)
        for value in turn.get("raw_evidence_indices", turn.get("evidence_indices", [])):
            if isinstance(value, int):
                raw_unique_evidence.add(value)
    turn_count = len(turns)
    summary = {
        "turn_count": turn_count,
        "reward_sum": reward_sum,
        "mean_reward": reward_sum / turn_count if turn_count else 0.0,
        "binary_reward_sum": binary_reward_sum,
        "mean_binary_reward": binary_reward_sum / turn_count if turn_count else 0.0,
        "unique_evidence_count": len(unique_evidence),
        "total_evidence_count": total_evidence_count,
        "unique_evidence_coverage": len(unique_evidence) / total_evidence_count if total_evidence_count else 0.0,
    }
    if evidence_items is not None:
        profile_indices = {item.get("index") for item in evidence_items if item.get("kind") == "profile_field"}
        legacy_output_indices = {item.get("index") for item in evidence_items if item.get("kind") == "output_requirement"}
        askable_output_indices = {
            item.get("index") for item in evidence_items if item.get("kind") == "askable_output_preference"
        }
        output_indices = legacy_output_indices | askable_output_indices
        profile_hits = {value for value in raw_unique_evidence if value in profile_indices}
        output_hits = {value for value in raw_unique_evidence if value in output_indices}
        legacy_output_hits = {value for value in raw_unique_evidence if value in legacy_output_indices}
        askable_output_hits = {value for value in raw_unique_evidence if value in askable_output_indices}
        summary.update(
            {
                "profile_evidence_count": len(profile_hits),
                "profile_total_evidence_count": len(profile_indices),
                "profile_evidence_coverage": len(profile_hits) / len(profile_indices) if profile_indices else 0.0,
                "output_evidence_count": len(output_hits),
                "output_total_evidence_count": len(output_indices),
                "output_evidence_coverage": len(output_hits) / len(output_indices) if output_indices else 0.0,
                "legacy_output_requirement_count": len(legacy_output_hits),
                "legacy_output_requirement_total_count": len(legacy_output_indices),
                "legacy_output_requirement_coverage": (
                    len(legacy_output_hits) / len(legacy_output_indices) if legacy_output_indices else 0.0
                ),
                "askable_output_preference_count": len(askable_output_hits),
                "askable_output_preference_total_count": len(askable_output_indices),
                "askable_output_preference_coverage": (
                    len(askable_output_hits) / len(askable_output_indices) if askable_output_indices else 0.0
                ),
            }
        )
    return summary
