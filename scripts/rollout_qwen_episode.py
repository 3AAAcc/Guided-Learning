#!/usr/bin/env python3
"""Roll out Qwen-style proactive information-gathering episodes.

This module owns the episode control flow. The default CLI policy is a mock
policy for smoke tests; real Qwen generation and verl rollout integration are
added in later phases.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Protocol

try:
    from scripts.build_ppo_dataset import build_policy_prompt
    from scripts.oracle_client import load_api_config, oracle_answer_question
    from scripts.local_model_oracle import LocalModelOracle
    from scripts.pipeline_utils import load_jsonl, write_jsonl
    from scripts.reward_model import EvidenceRewardState, summarize_episode_rewards
except ModuleNotFoundError:
    from build_ppo_dataset import build_policy_prompt
    from oracle_client import load_api_config, oracle_answer_question
    from local_model_oracle import LocalModelOracle
    from pipeline_utils import load_jsonl, write_jsonl
    from reward_model import EvidenceRewardState, summarize_episode_rewards


class Policy(Protocol):
    def generate_question(self, prompt: str, history: list[dict[str, str]], env: dict[str, Any]) -> str:
        ...


OracleFn = Callable[[dict[str, Any], str, list[dict[str, str]]], dict[str, Any]]


class MockPolicy:
    """Deterministic policy for tests and smoke runs."""

    def __init__(self, questions: list[str] | None = None) -> None:
        self.questions = list(
            questions
            or [
                "你的学习背景或当前身份是什么？",
                "你现在已有的相关基础是什么？",
                "你希望达到什么具体学习目标？",
                "你每周或每天能投入多少学习时间？",
                "目前最影响你学习推进的限制是什么？",
            ]
        )
        self.position = 0

    def generate_question(self, prompt: str, history: list[dict[str, str]], env: dict[str, Any]) -> str:
        if self.position >= len(self.questions):
            return ""
        question = self.questions[self.position]
        self.position += 1
        return question


class QwenPolicy:
    """Local Hugging Face Qwen policy for question generation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 96,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 96,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> "QwenPolicy":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=True,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def _format_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": "你是主动信息收集助手，只提出一个澄清问题。"},
                {"role": "user", "content": prompt},
            ]
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                return prompt
        return prompt

    def _input_length(self, inputs: Any) -> int:
        input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
        if hasattr(input_ids, "shape"):
            return int(input_ids.shape[-1])
        if input_ids and isinstance(input_ids, list):
            return len(input_ids[0])
        return 0

    def _clean_question(self, text: str) -> str:
        for prefix in ["Assistant:", "assistant:", "问题：", "澄清问题：", "答："]:
            text = text.replace(prefix, "")
        for line in text.strip().splitlines():
            stripped = line.strip().strip('"“”')
            if stripped:
                return stripped
        return ""

    def generate_question(self, prompt: str, history: list[dict[str, str]], env: dict[str, Any]) -> str:
        formatted_prompt = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        prompt_len = self._input_length(inputs)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature,
            top_p=self.top_p,
            eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
        )
        output_ids = outputs[0]
        try:
            generated_ids = output_ids[prompt_len:] if prompt_len else output_ids
        except TypeError:
            generated_ids = output_ids
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return self._clean_question(text)


STOP_ACTION = "STOP"
STOP_ACTION_TEXTS = {"stop", "停止", "停止提问", "不再提问"}


def is_stop_action(text: str) -> bool:
    normalized = str(text).strip().strip('"“”').strip()
    normalized_lower = normalized.lower()
    if normalized_lower in STOP_ACTION_TEXTS:
        return True
    # Accept short markdown/list variants, but avoid matching ordinary long sentences.
    compact = normalized.replace(" ", "")
    if compact in {"停止", "停止提问", "不再提问"}:
        return True
    return False


def scoped_evidence_indices(env: dict[str, Any], evidence_indices: list[Any], reward_evidence_scope: str) -> list[int]:
    normalized = sorted({value for value in evidence_indices if isinstance(value, int) and value >= 0})
    if reward_evidence_scope == "all":
        return normalized
    if reward_evidence_scope == "profile":
        profile_indices = {
            item.get("index")
            for item in env.get("evidence_items", [])
            if item.get("kind") == "profile_field"
        }
        return [value for value in normalized if value in profile_indices]
    raise ValueError(f"unsupported reward_evidence_scope: {reward_evidence_scope}")


def rollout_episode(
    env: dict[str, Any],
    policy: Policy,
    oracle_fn: OracleFn,
    max_turns: int | None = None,
    reward_mode: str = "binary",
    policy_state_mode: str = "none",
    reward_evidence_scope: str = "all",
    allow_stop: bool = False,
    min_stop_turn: int = 5,
) -> dict[str, Any]:
    turn_budget = int(max_turns or env.get("turn_budget", 5))
    reward_state = EvidenceRewardState(reward_mode=reward_mode, evidence_items=env.get("evidence_items", []))
    history: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    stopped_early = False
    stopped_by_policy = False
    stop_turn: int | None = None
    stop_text: str | None = None

    visible = env.get("visible", {})
    objective = str(visible.get("objective", ""))
    user_input = str(visible.get("user_input", ""))

    if policy_state_mode not in {"none", "covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"}:
        raise ValueError(f"unsupported policy_state_mode: {policy_state_mode}")
    if reward_evidence_scope not in {"all", "profile"}:
        raise ValueError(f"unsupported reward_evidence_scope: {reward_evidence_scope}")

    for turn_number in range(1, turn_budget + 1):
        if policy_state_mode in {"covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"}:
            prompt = build_policy_prompt(
                objective,
                user_input,
                history=history,
                evidence_items=env.get("evidence_items", []),
                covered_evidence_indices=reward_state.covered_evidence_indices,
                allow_stop=allow_stop,
                min_stop_turn=min_stop_turn,
                state_mode=policy_state_mode,
            )
        else:
            prompt = build_policy_prompt(
                objective, user_input, history=history, allow_stop=allow_stop, min_stop_turn=min_stop_turn
            )
        question = policy.generate_question(prompt, history, env).strip()
        if not question:
            stopped_early = True
            break
        if allow_stop and turn_number >= min_stop_turn and is_stop_action(question):
            stopped_early = True
            stopped_by_policy = True
            stop_turn = turn_number
            stop_text = question
            break

        oracle_result = oracle_fn(env, question, history)
        answer = str(oracle_result.get("answer", "")).strip()
        raw_evidence_indices = oracle_result.get("evidence_indices", [])
        evidence_indices = scoped_evidence_indices(env, raw_evidence_indices, reward_evidence_scope)
        reward_result = reward_state.score(evidence_indices)
        turn = {
            "turn": turn_number,
            "prompt": prompt,
            "question": question,
            "answer": answer,
            "raw_evidence_indices": sorted({value for value in raw_evidence_indices if isinstance(value, int) and value >= 0}),
            **reward_result,
        }
        turns.append(turn)
        history.append({"question": question, "answer": answer})

    if reward_evidence_scope == "profile":
        total_evidence_count = sum(1 for item in env.get("evidence_items", []) if item.get("kind") == "profile_field")
    else:
        total_evidence_count = len(env.get("evidence_items", []))
    summary = summarize_episode_rewards(
        turns,
        total_evidence_count=total_evidence_count,
        evidence_items=env.get("evidence_items", []),
    )
    return {
        "id": env.get("id"),
        "split": env.get("split"),
        "turns": turns,
        "stopped_early": stopped_early,
        "stopped_by_policy": stopped_by_policy,
        "stop_turn": stop_turn,
        "stop_text": stop_text,
        "reward_mode": reward_mode,
        "policy_state_mode": policy_state_mode,
        "reward_evidence_scope": reward_evidence_scope,
        "allow_stop": allow_stop,
        "min_stop_turn": min_stop_turn,
        "covered_evidence_indices": turns[-1]["covered_evidence_indices"] if turns else [],
        **summary,
    }


def make_api_oracle(config: dict[str, Any], retries: int = 2) -> OracleFn:
    def _oracle(env: dict[str, Any], question: str, history: list[dict[str, str]]) -> dict[str, Any]:
        return oracle_answer_question(env, question=question, history=history, config=config, retries=retries)

    return _oracle


def rollout_records(
    records: list[dict[str, Any]],
    policy_name: str,
    oracle_name: str,
    model_path: str | Path | None = None,
    api_config: dict[str, Any] | None = None,
    oracle_model_path: str | Path | None = None,
    max_turns: int = 5,
    reward_mode: str = "binary",
    policy_state_mode: str = "none",
    reward_evidence_scope: str = "all",
    allow_stop: bool = False,
    min_stop_turn: int = 5,
    retries: int = 2,
    device_map: str = "auto",
    oracle_device_map: str = "auto",
) -> list[dict[str, Any]]:
    trajectories: list[dict[str, Any]] = []
    if oracle_name == "api":
        if api_config is None:
            raise ValueError("api_config is required for oracle=api")
        oracle_fn = make_api_oracle(api_config, retries=retries)
    elif oracle_name == "local-model":
        if oracle_model_path is None:
            raise ValueError("--oracle-model-path is required for --oracle local-model")
        local_oracle = LocalModelOracle.from_pretrained(oracle_model_path, device_map=oracle_device_map)
        def oracle_fn(env: dict[str, Any], question: str, history: list[dict[str, str]]) -> dict[str, Any]:
            return local_oracle.answer_question(env, question=question, history=history)
    elif oracle_name == "echo":
        def oracle_fn(env: dict[str, Any], question: str, history: list[dict[str, str]]) -> dict[str, Any]:
            item = env.get("evidence_items", [{}])[len(history) % max(1, len(env.get("evidence_items", [])))]
            return {"answer": str(item.get("text", "")), "evidence_indices": [item.get("index", -1)]}
    else:
        raise ValueError(f"unsupported oracle: {oracle_name}")

    if policy_name == "qwen":
        if model_path is None:
            raise ValueError("--model-path is required for --policy qwen")
        policy: Policy = QwenPolicy.from_pretrained(model_path, device_map=device_map)
    elif policy_name == "mock":
        policy = MockPolicy()
    else:
        raise ValueError(f"unsupported policy: {policy_name}")

    for env in records:
        trajectories.append(
            rollout_episode(
                env,
                policy=policy,
                oracle_fn=oracle_fn,
                max_turns=max_turns,
                reward_mode=reward_mode,
                policy_state_mode=policy_state_mode,
                reward_evidence_scope=reward_evidence_scope,
                allow_stop=allow_stop,
                min_stop_turn=min_stop_turn,
            )
        )
    return trajectories


def main() -> int:
    parser = argparse.ArgumentParser(description="Roll out proactive information-gathering episodes")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=["mock", "qwen"], default="mock")
    parser.add_argument("--oracle", choices=["echo", "api", "local-model"], default="echo")
    parser.add_argument("--api-config", type=Path, default=Path("config/api_config.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--oracle-model-path", type=Path, default=Path("models/Qwen2.5-72B-Instruct"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--oracle-device-map", default="auto")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--reward-mode", choices=["binary", "shaped", "shaped-v2"], default="binary")
    parser.add_argument("--reward-evidence-scope", choices=["all", "profile"], default="all")
    parser.add_argument("--policy-state-mode", choices=["none", "covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"], default="none")
    parser.add_argument("--allow-stop", action="store_true")
    parser.add_argument("--min-stop-turn", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    records = load_jsonl(args.input)
    if args.limit is not None:
        records = records[: args.limit]
    config = load_api_config(args.api_config) if args.oracle == "api" else None
    trajectories = rollout_records(
        records,
        policy_name=args.policy,
        oracle_name=args.oracle,
        model_path=args.model_path,
        api_config=config,
        oracle_model_path=args.oracle_model_path,
        max_turns=args.max_turns,
        reward_mode=args.reward_mode,
        policy_state_mode=args.policy_state_mode,
        reward_evidence_scope=args.reward_evidence_scope,
        allow_stop=args.allow_stop,
        min_stop_turn=args.min_stop_turn,
        retries=args.retries,
        device_map=args.device_map,
        oracle_device_map=args.oracle_device_map,
    )
    write_jsonl(args.output, trajectories)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
