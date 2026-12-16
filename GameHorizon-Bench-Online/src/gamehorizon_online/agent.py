from __future__ import annotations
import base64
import copy
import hashlib
import io
import json
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Mapping, MutableMapping, Sequence
from urllib.parse import urlsplit
import httpx
import numpy as np
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from PIL import Image
from .resources import prompt_text

SINGLE_ACTION_SYSTEM_PROMPT = prompt_text()
PROMPT_PROFILES = {"r6": SINGLE_ACTION_SYSTEM_PROMPT}
API_FORMATS = ("auto", "openai", "responses", "gemini")


class _RetryableGeminiError(RuntimeError):
    """Transient HTTP status error returned by a Gemini REST endpoint."""


class _RetryableResponsesError(RuntimeError):
    """Transient failure reported inside a successful HTTP/SSE connection."""


def _is_retryable_responses_error(exc: Exception) -> bool:
    return (
        _is_retryable_api_error(exc)
        or isinstance(exc, (httpx.TransportError, _RetryableResponsesError))
        or isinstance(exc, APIError)
        and "upstream websocket closed before the response completed" in str(exc).lower()
    )


def _redact_secret(text: str, secret: str | None) -> str:
    if isinstance(secret, str) and secret and secret != "EMPTY":
        return text.replace(secret, "[redacted]")
    return text


def _is_retryable_api_error(exc: Exception) -> bool:
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError)
        and (exc.status_code in {408, 409, 429} or exc.status_code >= 500)
    )


def _is_retryable_httpx_error(exc: Exception) -> bool:
    return isinstance(exc, httpx.TransportError) or (
        isinstance(exc, httpx.HTTPStatusError)
        and (
            exc.response.status_code in {408, 409, 429}
            or exc.response.status_code >= 500
        )
    )


def _resolve_api_format(base_url: str, api_format: str = "auto") -> str:
    normalized = (api_format or "auto").strip().lower()
    if normalized not in API_FORMATS:
        choices = ", ".join(API_FORMATS)
        raise ValueError(f"api_format must be one of: {choices}")
    if normalized != "auto":
        return normalized
    lowered_path = urlsplit(base_url).path.rstrip("/").lower()
    if (
        ":generatecontent" in lowered_path
        or ":streamgeneratecontent" in lowered_path
        or "/v1beta" in lowered_path
        or "/v1alpha" in lowered_path
        or lowered_path.endswith("/gemini")
        or "/gemini/" in lowered_path
    ):
        return "gemini"
    return "openai"


def _extract_gemini_model_from_url(base_url: str) -> str | None:
    match = re.search(
        r"/models/([^/:?]+):(?:stream)?generateContent$",
        base_url.rstrip("/"),
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def _build_gemini_endpoint(base_url: str, model: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.lower().endswith(":generatecontent"):
        return cleaned
    if cleaned.lower().endswith(":streamgeneratecontent"):
        return re.sub(
            r":streamGenerateContent$",
            ":generateContent",
            cleaned,
            flags=re.IGNORECASE,
        )
    clean_model = model.removeprefix("models/")
    if cleaned.endswith("/models"):
        return f"{cleaned}/{clean_model}:generateContent"
    if cleaned.endswith(("/v1beta", "/v1alpha")):
        return f"{cleaned}/models/{clean_model}:generateContent"
    if cleaned.endswith("/gemini"):
        return f"{cleaned}/v1beta/models/{clean_model}:generateContent"
    if not urlsplit(cleaned).path:
        return f"{cleaned}/v1beta/models/{clean_model}:generateContent"
    return f"{cleaned}/models/{clean_model}:generateContent"


def _build_gemini_models_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/models"):
        return cleaned
    if cleaned.endswith(("/v1beta", "/v1alpha")):
        return f"{cleaned}/models"
    if cleaned.endswith("/gemini"):
        return f"{cleaned}/v1beta/models"
    if not urlsplit(cleaned).path:
        return f"{cleaned}/v1beta/models"
    return f"{cleaned}/models"


def _extract_gemini_text(data: Mapping[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return ""
    content = first.get("content")
    if not isinstance(content, Mapping):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    visible = [
        part["text"]
        for part in parts
        if isinstance(part, Mapping)
        and isinstance(part.get("text"), str)
        and not bool(part.get("thought"))
    ]
    if visible:
        return "\n".join(visible)
    fallback = [
        part["text"]
        for part in parts
        if isinstance(part, Mapping) and isinstance(part.get("text"), str)
    ]
    return "\n".join(fallback)


def _gemini_generation_config(
    *,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    thinking_mode: str,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_tokens),
    }
    thinking_config: dict[str, Any] = {}
    if thinking_mode == "disabled":
        thinking_config["thinkingBudget"] = 0
    if reasoning_effort is not None:
        level_map = {"low": "LOW", "high": "HIGH", "max": "HIGH"}
        thinking_config["thinkingLevel"] = level_map[reasoning_effort]
    if thinking_config:
        config["thinkingConfig"] = thinking_config
    return config


def _completion_token_field(model: str, api_format: str = "openai") -> str:
    del model
    if api_format == "responses":
        return "max_output_tokens"
    return "maxOutputTokens" if api_format == "gemini" else "max_tokens"


def _completion_temperature_kwargs(model: str, temperature: float) -> dict[str, float]:
    return {"temperature": float(temperature)}


BUTTON_KEYS = (
    "attack",
    "back",
    "forward",
    "jump",
    "left",
    "right",
    "sneak",
    "sprint",
    "use",
    "drop",
    "inventory",
    "hotbar.1",
    "hotbar.2",
    "hotbar.3",
    "hotbar.4",
    "hotbar.5",
    "hotbar.6",
    "hotbar.7",
    "hotbar.8",
    "hotbar.9",
)
PULSE_BUTTON_KEYS = ("attack", "use", "inventory", "drop")
FULL_TASK_CONTEXT_MODES = ("ledger", "instructions-only")
LEVEL2_CONTEXT_MODES = ("legacy", "include", "exclude")
WORKING_MEMORY_MODES = ("off", "hybrid_v1")
HYBRID_MEMORY_SCHEMA_VERSION = "hybrid_v1"
HYBRID_CONTROLLER_MODES = ("SEARCH", "WORLD", "GUI", "COMBAT", "VERIFY")
HYBRID_GOAL_STATUSES = ("active", "self_confirmed", "reopen")


class MemoryValidationError(ValueError):
    """A candidate response contains an invalid untrusted memory update."""


class SemanticActionError(ValueError):
    """A syntactically valid candidate violates the runtime action policy."""


def prompt_sha256(prompt: str) -> str:
    """Return the stable audit digest for the exact prompt sent to the model."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def load_single_action_prompt(
    profile: str = "r6", system_prompt_file: Path | str | None = None
) -> tuple[str, str, str]:
    """Resolve a named or external single-step prompt with audit metadata."""
    if system_prompt_file is not None:
        path = Path(system_prompt_file).expanduser().resolve()
        prompt = path.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"VLM system prompt file is empty: {path}")
        resolved_profile = f"file:{path.name}"
    else:
        try:
            prompt = PROMPT_PROFILES[profile]
        except KeyError as exc:
            available = ", ".join(sorted(PROMPT_PROFILES))
            raise ValueError(
                f"unknown VLM prompt profile {profile!r}; available: {available}"
            ) from exc
        resolved_profile = profile
    return (resolved_profile, prompt, prompt_sha256(prompt))


SINGLE_ACTION_USER_PROMPT = (
    "Return exactly one complete JSON action for the next environment step."
)


def _as_bool_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return 1 if float(value) >= 0.5 else 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return 1
        if lowered in {"0", "false", "no", "off", ""}:
            return 0
    return 0


def _extract_json_object(text: str) -> dict[str, Any]:
    """Best-effort JSON object extraction from a VLM response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub("^```(?:json)?\\s*", "", cleaned)
        cleaned = re.sub("\\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    match = re.search("\\{.*\\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in model output")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value is not an object")
    return payload


def _encode_image_b64(image: np.ndarray, *, max_side: int = 640) -> str:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in {3, 4}:
        raise ValueError(f"expected HxWxC image, got shape={array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[-1] == 4:
        array = array[..., :3]
    pil = Image.fromarray(array, mode="RGB")
    width, height = pil.size
    scale = min(1.0, float(max_side) / float(max(width, height)))
    if scale < 1.0:
        pil = pil.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BILINEAR,
        )
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _completion_token_kwargs(model: str, max_tokens: int) -> dict[str, int]:
    return {_completion_token_field(model): int(max_tokens)}


def _completion_reasoning_kwargs(
    reasoning_effort: str | None, thinking_mode: str
) -> dict[str, dict[str, object]]:
    """Inject provider-specific top-level reasoning controls via OpenAI extra_body."""
    extra_body: dict[str, object] = {}
    if reasoning_effort is not None:
        extra_body["reasoning_effort"] = reasoning_effort
    if thinking_mode != "default":
        extra_body["thinking"] = {"type": thinking_mode}
    return {"extra_body": extra_body} if extra_body else {}


class VlmActionAgent:
    """VLM closed-loop controller with env-space JSON actions."""

    def __init__(
        self,
        *,
        env: Any,
        base_url: str,
        api_key: str = "EMPTY",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        action_chunk: int = 1,
        max_repeat: int = 20,
        history_num: int = 2,
        camera_max_abs: float = 10.0,
        image_max_side: int = 640,
        trace_path: Path | str | None = None,
        timeout: float = 120.0,
        max_retries: int = 5,
        prompt_profile: str = "r6",
        system_prompt_file: Path | str | None = None,
        full_task_context: str = "ledger",
        level2_context_mode: str = "exclude",
        working_memory_mode: str = "hybrid_v1",
        semantic_repair_limit: int = 1,
        reasoning_effort: str | None = None,
        thinking_mode: str = "default",
        api_format: str = "auto",
    ) -> None:
        self.env = env
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "EMPTY"
        self.api_format = _resolve_api_format(self.base_url, api_format)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.action_chunk = int(action_chunk)
        if self.action_chunk != 1:
            raise ValueError("R6 requires action_chunk=1")
        self.max_repeat = max(1, int(max_repeat))
        self.history_num = max(0, int(history_num))
        self.camera_max_abs = float(camera_max_abs)
        self.image_max_side = int(image_max_side)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        if reasoning_effort not in {None, "low", "high", "max"}:
            raise ValueError("reasoning_effort must be low, high, max, or None")
        if thinking_mode not in {"default", "enabled", "disabled"}:
            raise ValueError("thinking_mode must be default, enabled, or disabled")
        self.reasoning_effort = reasoning_effort
        self.thinking_mode = thinking_mode
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if full_task_context not in FULL_TASK_CONTEXT_MODES:
            choices = ", ".join(FULL_TASK_CONTEXT_MODES)
            raise ValueError(f"full_task_context must be one of: {choices}")
        self.full_task_context = full_task_context
        if level2_context_mode not in LEVEL2_CONTEXT_MODES:
            choices = ", ".join(LEVEL2_CONTEXT_MODES)
            raise ValueError(f"level2_context_mode must be one of: {choices}")
        self.level2_context_mode = level2_context_mode
        if working_memory_mode not in WORKING_MEMORY_MODES:
            choices = ", ".join(WORKING_MEMORY_MODES)
            raise ValueError(f"working_memory_mode must be one of: {choices}")
        self.working_memory_mode = working_memory_mode
        self.semantic_repair_limit = int(semantic_repair_limit)
        if self.semantic_repair_limit not in {0, 1}:
            raise ValueError("semantic_repair_limit must be 0 or 1")
        if self.working_memory_mode in {"hybrid_v1"} and self.action_chunk != 1:
            raise ValueError("hybrid working memory requires action_chunk=1")
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self._last_user_prompt_text: str | None = None
        self._last_scheduler_context_sent: bool | None = None
        self._response_parameters: dict[str, Any] = {}
        self.client: Any
        if self.api_format == "gemini":
            self.client = httpx.Client(timeout=self.timeout)
            if model:
                self.model = model
            else:
                inferred = _extract_gemini_model_from_url(self.base_url)
                self.model = inferred or self._discover_gemini_model()
        else:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
            if model:
                self.model = model
            else:
                models = self.client.models.list()
                if not models.data:
                    raise RuntimeError(f"No models available at {self.base_url}")
                self.model = models.data[0].id
        self._queue: Deque[dict[str, Any]] = deque()
        self._history: Deque[tuple[str, str, str]] = deque(maxlen=self.history_num)
        self._episode_ledger: list[dict[str, Any]] = []
        self._episode_context: dict[str, Any] = {}
        self._isolated_task = ""
        self._unordered_instructions: tuple[str, ...] = ()
        self._unordered_combined_instruction = ""
        self._current_instruction = ""
        self._stage_index = 0
        self._stage_count = 0
        self._stage_step = 0
        self._current_status = "inactive"
        self._current_transition_reason = None
        self._stagnation_count = 0
        self._last_frame_signature: np.ndarray | None = None
        self._last_action_spec: dict[str, Any] | None = None
        self._fresh_stage_frame_sha256: str | None = None
        self._working_memory: dict[str, Any] = {}
        self._runtime_effect_memory: dict[str, Any] = {}
        self._pending_effect: dict[str, Any] | None = None
        self._recent_action_variations: Deque[str] = deque(maxlen=4)
        self._last_action_signature: str | None = None
        self._same_action_run = 0
        self._verification_wait_used = False
        self._stats: dict[str, int] = {
            "model_calls": 0,
            "request_retries": 0,
            "parse_failures": 0,
            "actions_emitted": 0,
            "noop_fallbacks": 0,
            "memory_rejections": 0,
            "semantic_rejections": 0,
            "semantic_repair_attempts": 0,
            "semantic_repair_successes": 0,
            "semantic_repair_failures": 0,
            "neutral_action_rejections": 0,
            "max_identical_action_run": 0,
            "strategy_change_rejections": 0,
            "focus_switch_rejections": 0,
            "focus_switches": 0,
            "sustained_attack_actions": 0,
        }
        self._reset_hybrid_episode_state()
        self.action_mode = "single_step"
        self.configure_single_action_prompt(
            prompt_profile, system_prompt_file, reset_state=False
        )

    def configure_single_action_prompt(
        self,
        profile: str = "r6",
        system_prompt_file: Path | str | None = None,
        *,
        reset_state: bool = True,
    ) -> dict[str, str]:
        """Switch the audited single-step prompt, clearing stale policy state."""
        self.prompt_profile, self._system_prompt, self.prompt_sha256 = (
            load_single_action_prompt(profile, system_prompt_file)
        )
        if reset_state:
            self.reset()
        return self.prompt_metadata

    def reset(self) -> None:
        """Reset all policy state at an episode boundary.

        Full-task stage transitions intentionally use ``begin_stage`` instead;
        calling this method between Level-1 instructions would discard the
        episode ledger and violate the persistent-world contract.
        """
        self._queue.clear()
        self._history.clear()
        self._episode_ledger.clear()
        self._episode_context = {}
        self._isolated_task = ""
        self._unordered_instructions = ()
        self._unordered_combined_instruction = ""
        self._current_instruction = ""
        self._stage_index = 0
        self._stage_count = 0
        self._stage_step = 0
        self._current_status = "inactive"
        self._current_transition_reason = None
        self._stagnation_count = 0
        self._last_frame_signature = None
        self._last_action_spec = None
        self._fresh_stage_frame_sha256 = None
        self._last_user_prompt_text = None
        self._last_scheduler_context_sent = None
        self._reset_hybrid_episode_state()

    @property
    def _hybrid_enabled(self) -> bool:
        return self.working_memory_mode in {"hybrid_v1"}

    @property
    def _memory_schema_version(self) -> str | None:
        if self.working_memory_mode == "hybrid_v1":
            return HYBRID_MEMORY_SCHEMA_VERSION
        return None

    def _reset_hybrid_episode_state(self) -> None:
        """Clear untrusted/tactical state without touching the trusted ledger."""
        self._working_memory = {
            "schema_version": self._memory_schema_version,
            "focus": None,
            "mode": "SEARCH",
            "intent": "inspect the current view",
            "evidence": "no visual evidence recorded",
            "goals": [],
        }
        self._runtime_effect_memory = {
            "last_model_action": None,
            "last_effect": "none",
            "frame_delta_mean": None,
            "frame_delta_class": "unavailable",
            "inventory_changed": False,
            "equipment_changed": False,
            "position_changed": False,
            "position_delta": None,
            "same_action_count": 0,
            "consecutive_empty_actions": 0,
            "no_progress_count": 0,
            "recent_action_variations": [],
            "cumulative_search_yaw": 0.0,
            "verification_available": False,
            "last_strategy": None,
            "last_blocker": None,
            "same_strategy_count": 0,
            "strategy_no_effect_count": 0,
            "strategy_change_required": False,
            "strategy_effect": "unavailable",
            "recent_strategy_outcomes": [],
        }
        self._pending_effect = None
        self._recent_action_variations.clear()
        self._last_action_signature = None
        self._same_action_run = 0
        self._verification_wait_used = False

    def _initialize_goal_memory(self, count: int, *, focus: int | None = None) -> None:
        if not self._hybrid_enabled:
            return
        self._working_memory["goals"] = [
            {"index": index, "status": "pending", "evidence": ""}
            for index in range(1, max(0, int(count)) + 1)
        ]
        self._working_memory["focus"] = focus
        if focus is not None and 1 <= focus <= len(self._working_memory["goals"]):
            self._working_memory["goals"][focus - 1]["status"] = "active"

    def begin_isolated_episode(
        self,
        *,
        task: str,
        instruction: str | None = None,
        observation: Any | None = None,
        confirmed_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Start a real one-stage isolated episode.

        ``instruction`` and ``observation`` are optional for compatibility with
        older callers.  New rollouts provide them so isolated and full-task
        requests share the same audited ledger schema.  The Level-2 task is
        retained internally but is never serialized by ``_long_range_summary``;
        visibility is controlled exclusively by ``level2_context_mode``.
        """
        self._isolated_task = str(task)
        self._queue.clear()
        self._history.clear()
        self._episode_ledger.clear()
        self._unordered_instructions = ()
        self._unordered_combined_instruction = ""
        self._episode_context = {
            "episode_type": "isolated_subtask",
            "task": self._isolated_task,
            "relation_type": "isolated",
            "world_reset_between_stages": False,
            "latest_confirmed_state": dict(confirmed_state or {}),
        }
        self._current_instruction = str(instruction or "")
        self._stage_index = 1
        self._stage_count = 1
        self._stage_step = 0
        self._current_status = "active"
        self._current_transition_reason = None
        self._stagnation_count = 0
        self._last_action_spec = None
        if observation is not None:
            self._last_frame_signature = self._frame_signature(observation)
            self._fresh_stage_frame_sha256 = hashlib.sha256(
                np.asarray(observation).tobytes()
            ).hexdigest()
        else:
            self._last_frame_signature = None
            self._fresh_stage_frame_sha256 = None
        self._last_user_prompt_text = None
        self._last_scheduler_context_sent = None
        self._reset_hybrid_episode_state()
        self._initialize_goal_memory(1, focus=1)

    def _level2_visible(self, *, full_task: bool) -> bool:
        if self.level2_context_mode == "include":
            return True
        if self.level2_context_mode == "exclude":
            return False
        return full_task

    @staticmethod
    def _frame_signature(observation: Any) -> np.ndarray:
        """Return a cheap, stable visual signature for stagnation accounting."""
        array = np.asarray(observation)
        if array.ndim != 3 or array.shape[-1] not in {3, 4}:
            raise ValueError(f"expected HxWxC image, got shape={array.shape}")
        if array.shape[-1] == 4:
            array = array[..., :3]
        height, width = array.shape[:2]
        ys = np.linspace(0, height - 1, 16, dtype=np.intp)
        xs = np.linspace(0, width - 1, 16, dtype=np.intp)
        return array[np.ix_(ys, xs)].astype(np.float32)

    def begin_episode(
        self,
        *,
        task: str,
        relation_type: str,
        stage_count: int,
        observation: Any,
        confirmed_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Start one persistent full-task episode without calling ``reset``."""
        self._queue.clear()
        self._history.clear()
        self._episode_ledger.clear()
        self._unordered_instructions = ()
        self._unordered_combined_instruction = ""
        self._episode_context = {
            "task": str(task),
            "relation_type": str(relation_type),
            "world_reset_between_stages": False,
            "latest_confirmed_state": dict(confirmed_state or {}),
        }
        self._current_instruction = ""
        self._stage_index = 0
        self._stage_count = int(stage_count)
        self._stage_step = 0
        self._current_status = "inactive"
        self._current_transition_reason = None
        self._stagnation_count = 0
        self._last_frame_signature = self._frame_signature(observation)
        self._last_action_spec = None
        self._fresh_stage_frame_sha256 = hashlib.sha256(
            np.asarray(observation).tobytes()
        ).hexdigest()
        self._last_user_prompt_text = None
        self._last_scheduler_context_sent = None
        self._reset_hybrid_episode_state()
        self._initialize_goal_memory(stage_count)

    def begin_unordered_episode(
        self,
        *,
        task: str,
        instructions: Sequence[str],
        combined_instruction: str,
        relation_type: str,
        observation: Any,
        confirmed_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Start one episode-wide unordered policy phase.

        The complete configured instruction set is fixed for the whole
        episode. Tracker completion state is deliberately not accepted here,
        so instructions-only requests cannot leak objective truth.
        """
        normalized = tuple((str(instruction) for instruction in instructions))
        if not normalized:
            raise ValueError("unordered full-task instructions must be non-empty")
        self.begin_episode(
            task=task,
            relation_type=relation_type,
            stage_count=len(normalized),
            observation=observation,
            confirmed_state=confirmed_state,
        )
        self._unordered_instructions = normalized
        self._unordered_combined_instruction = str(combined_instruction)
        self._episode_context["objective_order_mode"] = "any-order"
        self._episode_context["unordered_instructions"] = list(normalized)
        self._current_instruction = self._unordered_combined_instruction
        self._current_status = "active"
        self._current_transition_reason = None
        if self._hybrid_enabled:
            initial_focus = 1
            self._working_memory["focus"] = initial_focus
            self._working_memory["mode"] = "SEARCH"
            self._working_memory["intent"] = "choose an actionable pending goal"
            self._working_memory["evidence"] = "no goal selected yet"
            if initial_focus is not None and self._working_memory["goals"]:
                self._working_memory["goals"][0]["status"] = "active"

    def observe_state(
        self, *, confirmed_state: Mapping[str, Any] | None = None
    ) -> None:
        """Refresh live trusted state without clearing any episode memory."""
        if self._episode_context:
            self._episode_context["latest_confirmed_state"] = dict(
                confirmed_state or {}
            )

    def begin_stage(
        self, *, instruction: str, stage_index: int, stage_count: int, observation: Any
    ) -> None:
        """Locally switch Level-1 stages while retaining the episode ledger."""
        self._queue.clear()
        self._history.clear()
        self._current_instruction = str(instruction)
        self._stage_index = int(stage_index)
        self._stage_count = int(stage_count)
        self._stage_step = 0
        self._current_status = "active"
        self._current_transition_reason = None
        self._stagnation_count = 0
        self._last_frame_signature = self._frame_signature(observation)
        self._last_action_spec = None
        self._fresh_stage_frame_sha256 = hashlib.sha256(
            np.asarray(observation).tobytes()
        ).hexdigest()
        if self._hybrid_enabled:
            for goal in self._working_memory.get("goals", []):
                if goal.get("status") == "active":
                    goal["status"] = "pending"
            if 1 <= self._stage_index <= len(self._working_memory.get("goals", [])):
                self._working_memory["goals"][self._stage_index - 1][
                    "status"
                ] = "active"
            self._working_memory.update(
                {
                    "focus": self._stage_index,
                    "mode": "SEARCH",
                    "intent": "inspect the new stage",
                    "evidence": "stage transition; tactics reset",
                }
            )
            self._pending_effect = None
            self._recent_action_variations.clear()
            self._last_action_signature = None
            self._same_action_run = 0
            self._verification_wait_used = False
            self._runtime_effect_memory.update(
                {
                    "last_model_action": None,
                    "last_effect": "none",
                    "same_action_count": 0,
                    "consecutive_empty_actions": 0,
                    "no_progress_count": 0,
                    "recent_action_variations": [],
                    "cumulative_search_yaw": 0.0,
                    "verification_available": False,
                    "last_strategy": None,
                    "last_blocker": None,
                    "same_strategy_count": 0,
                    "strategy_no_effect_count": 0,
                    "strategy_change_required": False,
                    "strategy_effect": "unavailable",
                    "recent_strategy_outcomes": [],
                }
            )

    def finish_stage(
        self,
        *,
        instruction: str,
        stage_index: int,
        completed: bool,
        transition_reason: str,
        stage_steps: int,
        confirmed_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Latch a compact, trusted record for later stages in the episode."""
        record = {
            "stage": int(stage_index),
            "instruction": str(instruction),
            "status": "completed" if completed else "incomplete",
            "transition_reason": str(transition_reason),
            "steps": int(stage_steps),
            "confirmed_state": dict(confirmed_state or {}),
        }
        for index, existing in enumerate(self._episode_ledger):
            if existing.get("stage") == record["stage"]:
                self._episode_ledger[index] = record
                break
        else:
            self._episode_ledger.append(record)
            self._episode_ledger.sort(key=lambda row: int(row.get("stage", 0)))
        if int(stage_index) == self._stage_index:
            self._current_status = record["status"]
            self._current_transition_reason = record["transition_reason"]

    def finish_episode(
        self,
        *,
        completed: bool,
        transition_reason: str,
        confirmed_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Latch terminal phase state after the final model-visible request."""
        self._current_status = "completed" if completed else "incomplete"
        self._current_transition_reason = str(transition_reason)
        self.observe_state(confirmed_state=confirmed_state)
        self._episode_context["final"] = {
            "status": self._current_status,
            "transition_reason": self._current_transition_reason,
            "confirmed_state": dict(confirmed_state or {}),
        }

    def _long_range_summary(self) -> str:
        episode = {
            key: value for key, value in self._episode_context.items() if key != "task"
        }
        ledger = self._episode_ledger or [{"status": "none_completed_yet"}]
        payload: dict[str, Any] = {
            "episode": episode,
            "completed_or_attempted_stages": ledger,
        }
        if self._unordered_instructions:
            payload["current_phase"] = {
                "name": "unordered_rollout",
                "status": self._current_status,
                "instructions": list(self._unordered_instructions),
                "phase_step": self._stage_step,
                "stagnant_frames": self._stagnation_count,
                "fresh_frame_sha256": self._fresh_stage_frame_sha256,
            }
        else:
            payload["current_stage"] = {
                "index": self._stage_index,
                "count": self._stage_count,
                "instruction": self._current_instruction,
                "status": self._current_status,
                "stage_step": self._stage_step,
                "stagnant_frames": self._stagnation_count,
                "fresh_frame_sha256": self._fresh_stage_frame_sha256,
            }
            if self._current_transition_reason is not None:
                payload["current_stage"][
                    "transition_reason"
                ] = self._current_transition_reason
        if self._unordered_instructions and self._current_transition_reason is not None:
            payload["current_phase"][
                "transition_reason"
            ] = self._current_transition_reason
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _observe_stage_frame(self, observation: Any) -> None:
        signature = self._frame_signature(observation)
        if self._last_frame_signature is not None:
            mean_delta = float(np.mean(np.abs(signature - self._last_frame_signature)))
            if mean_delta < 1.5:
                self._stagnation_count += 1
            else:
                self._stagnation_count = 0
        self._last_frame_signature = signature
        self._stage_step += 1

    @staticmethod
    def _stable_action_signature(action_spec: Mapping[str, Any]) -> str:
        return json.dumps(dict(action_spec), sort_keys=True, separators=(",", ":"))

    def _normalize_action_spec(self, action_spec: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize the public action schema without touching the environment."""
        normalized = dict(action_spec)
        if "hotbar" in normalized:
            raw_slot = normalized.pop("hotbar")
            if isinstance(raw_slot, bool):
                raise ValueError("hotbar alias must be an integer from 1 to 9")
            try:
                slot = int(raw_slot)
            except (TypeError, ValueError) as exc:
                raise ValueError("hotbar alias must be an integer from 1 to 9") from exc
            if isinstance(raw_slot, (float, np.floating)) and float(raw_slot) != slot:
                raise ValueError("hotbar alias must be an integer from 1 to 9")
            if slot not in range(1, 10):
                raise ValueError("hotbar alias must be an integer from 1 to 9")
            key = f"hotbar.{slot}"
            if key in normalized:
                raise ValueError(f"hotbar alias conflicts with canonical key {key}")
            normalized[key] = 1
        unknown = sorted(
            (key for key in normalized if key not in BUTTON_KEYS and key != "camera")
        )
        if unknown:
            raise ValueError(f"unknown action keys: {', '.join(unknown)}")
        result: dict[str, Any] = {}
        for key in BUTTON_KEYS:
            if key in normalized and _as_bool_int(normalized[key]):
                result[key] = 1
        camera = normalized.get("camera", [0.0, 0.0])
        if not isinstance(camera, (list, tuple, np.ndarray)) or len(camera) != 2:
            raise ValueError("camera must be a length-2 sequence")
        yaw = float(
            np.clip(float(camera[0]), -self.camera_max_abs, self.camera_max_abs)
        )
        pitch = float(
            np.clip(float(camera[1]), -self.camera_max_abs, self.camera_max_abs)
        )
        if yaw or pitch or "camera" in normalized:
            result["camera"] = [yaw, pitch]
        return result

    @staticmethod
    def _is_neutral_spec(action_spec: Mapping[str, Any]) -> bool:
        if any((_as_bool_int(action_spec.get(key, 0)) for key in BUTTON_KEYS)):
            return False
        camera = action_spec.get("camera", [0.0, 0.0])
        return not camera or (float(camera[0]) == 0.0 and float(camera[1]) == 0.0)

    @staticmethod
    def _hotbar_only_slot(action_spec: Mapping[str, Any]) -> str | None:
        active = [key for key in BUTTON_KEYS if _as_bool_int(action_spec.get(key, 0))]
        camera = action_spec.get("camera", [0.0, 0.0])
        camera_active = bool(float(camera[0]) or float(camera[1]))
        if len(active) == 1 and active[0].startswith("hotbar.") and (not camera_active):
            return active[0]
        return None

    @staticmethod
    def _camera_only(action_spec: Mapping[str, Any]) -> bool:
        if any((_as_bool_int(action_spec.get(key, 0)) for key in BUTTON_KEYS)):
            return False
        camera = action_spec.get("camera", [0.0, 0.0])
        return bool(float(camera[0]) or float(camera[1]))

    def _validate_hybrid_memory(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if set(payload) != {"reasoning", "memory", "action"}:
            raise MemoryValidationError(
                "top-level keys must be exactly reasoning, memory, action"
            )
        reasoning = payload.get("reasoning")
        if not isinstance(reasoning, str) or len(reasoning.split()) > 12:
            raise MemoryValidationError(
                "reasoning must be a string of at most 12 words"
            )
        memory = payload.get("memory")
        if not isinstance(memory, Mapping):
            raise MemoryValidationError("memory must be an object")
        expected_memory_keys = {"focus", "mode", "intent", "evidence", "goal_update"}
        if set(memory) != expected_memory_keys:
            raise MemoryValidationError(
                "memory keys do not match the active hybrid schema"
            )
        focus = memory.get("focus")
        if isinstance(focus, bool) or not isinstance(focus, (int, np.integer)):
            raise MemoryValidationError("memory.focus must be an integer")
        focus = int(focus)
        if not 1 <= focus <= self._stage_count:
            raise MemoryValidationError("memory.focus is outside the Level-1 range")
        if not self._unordered_instructions and focus != self._stage_index:
            raise MemoryValidationError(
                "causal memory.focus must equal the current stage"
            )
        mode = memory.get("mode")
        if mode not in HYBRID_CONTROLLER_MODES:
            raise MemoryValidationError("memory.mode is invalid")
        intent = memory.get("intent")
        evidence = memory.get("evidence")
        for name, value in (("intent", intent), ("evidence", evidence)):
            if not isinstance(value, str) or len(value) > 80:
                raise MemoryValidationError(
                    f"memory.{name} must be at most 80 characters"
                )
        goal_update = memory.get("goal_update")
        normalized_update = None
        if goal_update is not None:
            if not isinstance(goal_update, Mapping) or set(goal_update) != {
                "index",
                "status",
                "evidence",
            }:
                raise MemoryValidationError(
                    "goal_update must contain exactly index, status, evidence"
                )
            goal_index = goal_update.get("index")
            if isinstance(goal_index, bool) or not isinstance(
                goal_index, (int, np.integer)
            ):
                raise MemoryValidationError("goal_update.index must be an integer")
            goal_index = int(goal_index)
            if not 1 <= goal_index <= self._stage_count:
                raise MemoryValidationError(
                    "goal_update.index is outside the Level-1 range"
                )
            if not self._unordered_instructions and goal_index != self._stage_index:
                raise MemoryValidationError(
                    "causal goal_update.index must equal the current stage"
                )
            status = goal_update.get("status")
            allowed_statuses = HYBRID_GOAL_STATUSES
            if status not in allowed_statuses:
                raise MemoryValidationError("goal_update.status is invalid")
            goal_evidence = goal_update.get("evidence")
            if not isinstance(goal_evidence, str) or len(goal_evidence) > 80:
                raise MemoryValidationError(
                    "goal_update.evidence must be at most 80 characters"
                )
            if status in {"self_confirmed", "reopen", "blocked"} and (
                not goal_evidence.strip()
            ):
                raise MemoryValidationError(
                    "self_confirmed/reopen/blocked goal updates require visual evidence"
                )
            normalized_update = {
                "index": goal_index,
                "status": status,
                "evidence": goal_evidence,
            }
        action = payload.get("action")
        if not isinstance(action, Mapping):
            raise ValueError("payload.action must be an object")
        normalized_memory = {
            "focus": focus,
            "mode": mode,
            "intent": intent,
            "evidence": evidence,
            "goal_update": normalized_update,
        }
        return normalized_memory

    def _validate_hybrid_action(
        self, action_spec: Mapping[str, Any], memory: Mapping[str, Any]
    ) -> dict[str, Any]:
        normalized = self._normalize_action_spec(action_spec)
        signature = self._stable_action_signature(normalized)
        candidate_run = (
            self._same_action_run + 1 if signature == self._last_action_signature else 1
        )
        neutral = self._is_neutral_spec(normalized)
        if neutral:
            allowed_verify = (
                memory.get("mode") == "VERIFY"
                and bool(self._runtime_effect_memory.get("verification_available"))
                and (not self._verification_wait_used)
            )
            if not allowed_verify:
                self._stats["neutral_action_rejections"] += 1
                raise SemanticActionError(
                    "empty, all-zero, and camera [0,0] actions require a fresh-effect VERIFY frame"
                )
        if self._camera_only(normalized) and candidate_run >= 3:
            raise SemanticActionError("third identical camera-only action")
        if self._hotbar_only_slot(normalized) is not None and candidate_run >= 2:
            raise SemanticActionError("second identical hotbar-only selection")
        if candidate_run >= 13:
            raise SemanticActionError("thirteenth identical action")
        return normalized

    def _commit_hybrid_memory(self, memory: Mapping[str, Any]) -> None:
        old_focus = self._working_memory.get("focus")
        old_mode = self._working_memory.get("mode")
        committed = {
            "focus": int(memory["focus"]),
            "mode": str(memory["mode"]),
            "intent": str(memory["intent"]),
            "evidence": str(memory["evidence"]),
        }
        self._working_memory.update(committed)
        update = memory.get("goal_update")
        if update is not None:
            goal = self._working_memory["goals"][int(update["index"]) - 1]
            status = "pending" if update["status"] == "reopen" else update["status"]
            goal.update({"status": status, "evidence": str(update["evidence"])})
        focus = int(memory["focus"])
        for goal in self._working_memory.get("goals", []):
            if goal["index"] == focus and goal["status"] in {"pending", "blocked"}:
                goal["status"] = "active"
            elif goal["index"] != focus and goal["status"] == "active":
                goal["status"] = "pending"
        if old_focus is not None and int(old_focus) != focus:
            self._stats["focus_switches"] += 1
        if old_focus != focus or old_mode != memory["mode"]:
            self._runtime_effect_memory["cumulative_search_yaw"] = 0.0

    def _record_accepted_action(
        self,
        action_spec: Mapping[str, Any],
        observation: Any,
        memory: Mapping[str, Any],
    ) -> None:
        signature = self._stable_action_signature(action_spec)
        self._same_action_run = (
            self._same_action_run + 1 if signature == self._last_action_signature else 1
        )
        self._last_action_signature = signature
        self._stats["max_identical_action_run"] = max(
            self._stats["max_identical_action_run"], self._same_action_run
        )
        self._recent_action_variations.append(signature)
        neutral = self._is_neutral_spec(action_spec)
        empty_count = int(
            self._runtime_effect_memory.get("consecutive_empty_actions", 0)
        )
        strategy = None
        previous_strategy = self._runtime_effect_memory.get("last_strategy")
        same_strategy_count = (
            int(self._runtime_effect_memory.get("same_strategy_count", 0)) + 1
            if strategy is not None and strategy == previous_strategy
            else 1 if strategy is not None else 0
        )
        self._runtime_effect_memory.update(
            {
                "last_model_action": dict(action_spec),
                "same_action_count": self._same_action_run,
                "consecutive_empty_actions": empty_count + 1 if neutral else 0,
                "recent_action_variations": list(self._recent_action_variations),
                "last_strategy": strategy,
                "last_blocker": memory.get("blocker"),
                "same_strategy_count": same_strategy_count,
            }
        )
        if memory.get("mode") == "SEARCH" and "camera" in action_spec:
            self._runtime_effect_memory["cumulative_search_yaw"] = round(
                float(self._runtime_effect_memory.get("cumulative_search_yaw", 0.0))
                + float(action_spec["camera"][0]),
                3,
            )
        if neutral:
            self._verification_wait_used = True
        else:
            self._verification_wait_used = False
        self._pending_effect = {
            "action": dict(action_spec),
            "strategy": strategy,
            "blocker": memory.get("blocker"),
            "frame_signature": self._frame_signature(observation),
            "confirmed_state": copy.deepcopy(
                self._episode_context.get("latest_confirmed_state", {})
            ),
        }
        if strategy == "SUSTAIN" and _as_bool_int(action_spec.get("attack", 0)):
            self._stats["sustained_attack_actions"] += 1

    @staticmethod
    def _position_delta(before: Any, after: Any) -> float | None:
        try:
            left = np.asarray(before, dtype=np.float64).reshape(-1)
            right = np.asarray(after, dtype=np.float64).reshape(-1)
            if left.size == 0 or left.size != right.size:
                return None
            return round(float(np.linalg.norm(right - left)), 4)
        except (TypeError, ValueError):
            return None

    def _refresh_runtime_effect(self, observation: Any) -> None:
        if not self._hybrid_enabled or self._pending_effect is None:
            return
        before = self._pending_effect
        current_signature = self._frame_signature(observation)
        frame_delta = float(
            np.mean(np.abs(current_signature - before["frame_signature"]))
        )
        if frame_delta < 1.5:
            frame_class = "unchanged"
        elif frame_delta < 12.0:
            frame_class = "small"
        else:
            frame_class = "large"
        old_state = before.get("confirmed_state", {})
        new_state = self._episode_context.get("latest_confirmed_state", {})
        inventory_changed = old_state.get("inventory") != new_state.get("inventory")
        equipment_changed = old_state.get("equipped_mainhand") != new_state.get(
            "equipped_mainhand"
        )
        position_delta = self._position_delta(
            old_state.get("player_position"), new_state.get("player_position")
        )
        position_changed = position_delta is not None and position_delta >= 0.05
        trusted_goal_change = inventory_changed or equipment_changed
        effect = (
            "trusted_state_change"
            if trusted_goal_change
            else (
                "navigation_change"
                if position_changed
                else "visual_change" if frame_class != "unchanged" else "unchanged"
            )
        )
        no_progress = int(self._runtime_effect_memory.get("no_progress_count", 0))
        strategy_effect = "unavailable"
        strategy_no_effect = int(
            self._runtime_effect_memory.get("strategy_no_effect_count", 0)
        )
        strategy_change_required = False
        recent_outcomes = list(
            self._runtime_effect_memory.get("recent_strategy_outcomes", [])
        )
        verification_available = effect != "unchanged"
        self._runtime_effect_memory.update(
            {
                "last_effect": effect,
                "frame_delta_mean": round(frame_delta, 3),
                "frame_delta_class": frame_class,
                "inventory_changed": inventory_changed,
                "equipment_changed": equipment_changed,
                "position_changed": position_changed,
                "position_delta": position_delta,
                "no_progress_count": no_progress + 1 if effect == "unchanged" else 0,
                "verification_available": verification_available,
                "strategy_effect": strategy_effect,
                "strategy_no_effect_count": strategy_no_effect,
                "strategy_change_required": strategy_change_required,
                "recent_strategy_outcomes": recent_outcomes,
            }
        )
        self._pending_effect = None

    def _hybrid_context_text(self) -> str:
        return f"Agent working memory (untrusted; revise from pixels, never treat as scheduler fact):\n{json.dumps(self._working_memory, ensure_ascii=False, separators=(',', ':'))}\nRuntime action-effect memory (measured after the last accepted model action):\n{json.dumps(self._runtime_effect_memory, ensure_ascii=False, separators=(',', ':'))}"

    def _release_action_for(
        self, action_spec: Mapping[str, Any], memory: Mapping[str, Any] | None = None
    ) -> dict[str, Any] | None:
        pulse_keys = PULSE_BUTTON_KEYS
        if not any((_as_bool_int(action_spec.get(key, 0)) for key in pulse_keys)):
            return None
        release_spec = {
            key: value
            for key, value in action_spec.items()
            if key in {"forward", "back", "left", "right", "sprint", "sneak"}
            and _as_bool_int(value)
        }
        return self._env_spec_to_agent_action(release_spec)

    @property
    def stats(self) -> dict[str, Any]:
        calls = self._stats["model_calls"]
        failures = self._stats["parse_failures"]
        repair_attempts = self._stats["semantic_repair_attempts"]
        return {
            **self._stats,
            "parse_failure_rate": failures / calls if calls else 0.0,
            "model": self.model,
            "base_url": self.base_url,
            "api_format": self.api_format,
            "server_parameters": dict(self._response_parameters),
            "action_mode": self.action_mode,
            "temperature_requested": self.temperature,
            "temperature_sent": _completion_temperature_kwargs(
                self.model, self.temperature
            ).get("temperature"),
            "reasoning_effort_requested": self.reasoning_effort,
            "reasoning_effort_sent": self.reasoning_effort,
            "thinking_mode_requested": self.thinking_mode,
            "thinking_mode_sent": (
                None if self.thinking_mode == "default" else self.thinking_mode
            ),
            "completion_token_field": _completion_token_field(
                self.model, self.api_format
            ),
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "max_tokens": self.max_tokens,
            "prompt_profile": self.prompt_profile,
            "prompt_sha256": self.prompt_sha256,
            "full_task_context": self.full_task_context,
            "level2_context_mode": self.level2_context_mode,
            "working_memory_mode": self.working_memory_mode,
            "memory_schema_version": self._memory_schema_version,
            "semantic_repair_limit": self.semantic_repair_limit,
            "semantic_repair_success_rate": (
                self._stats["semantic_repair_successes"] / repair_attempts
                if repair_attempts
                else 0.0
            ),
            "working_memory": copy.deepcopy(self._working_memory),
            "effect_memory": copy.deepcopy(self._runtime_effect_memory),
            "user_prompt_text": self._last_user_prompt_text,
            "scheduler_context_sent": self._last_scheduler_context_sent,
            "objective_order_mode": self._episode_context.get("objective_order_mode"),
            "unordered_instructions": list(self._unordered_instructions),
            "persistent_episode_summary": self._long_range_summary(),
        }

    @property
    def prompt_metadata(self) -> dict[str, str]:
        return {
            "profile": self.prompt_profile,
            "sha256": self.prompt_sha256,
            "text": self._system_prompt,
        }

    def consume_stats(self) -> dict[str, Any]:
        snapshot = self.stats
        self._stats = {
            "model_calls": 0,
            "request_retries": 0,
            "parse_failures": 0,
            "actions_emitted": 0,
            "noop_fallbacks": 0,
            "memory_rejections": 0,
            "semantic_rejections": 0,
            "semantic_repair_attempts": 0,
            "semantic_repair_successes": 0,
            "semantic_repair_failures": 0,
            "neutral_action_rejections": 0,
            "max_identical_action_run": 0,
            "strategy_change_rejections": 0,
            "focus_switch_rejections": 0,
            "focus_switches": 0,
            "sustained_attack_actions": 0,
        }
        return snapshot

    def forward(
        self,
        observations: Sequence[Any],
        instructions: Sequence[str],
        verbos: bool = False,
        need_crafting_table: bool = False,
    ) -> dict[str, Any]:
        del need_crafting_table
        if not observations:
            raise ValueError("observations must be non-empty")
        instruction = instructions[0] if instructions else ""
        if (
            self._unordered_combined_instruction
            and instruction != self._unordered_combined_instruction
        ):
            raise ValueError(
                "unordered full-task instruction set changed during the episode"
            )
        if self._stage_index and instruction != self._current_instruction:
            raise ValueError(
                "full-task instruction changed without begin_stage local transition"
            )
        self._refresh_runtime_effect(observations[0])
        self._observe_stage_frame(observations[0])
        if self._queue:
            action = self._queue.popleft()
            self._stats["actions_emitted"] += 1
            return copy.deepcopy(action)
        if self._hybrid_enabled:
            return self._forward_hybrid(
                observation=observations[0], instruction=instruction, verbos=verbos
            )
        image_b64 = _encode_image_b64(observations[0], max_side=self.image_max_side)
        raw_text, elapsed = self._call_model(image_b64, instruction)
        if verbos:
            print(raw_text)
        parsed_ok = True
        try:
            payload = _extract_json_object(raw_text)
            agent_actions = [self._payload_to_single_agent_action(payload)]
        except Exception as exc:
            parsed_ok = False
            self._stats["parse_failures"] += 1
            self._stats["noop_fallbacks"] += 1
            agent_actions = [self._noop_agent_action()]
            self._append_trace(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "action_mode": self.action_mode,
                    "instruction": instruction,
                    "raw": raw_text,
                    "elapsed_seconds": elapsed,
                }
            )
        else:
            trace_row = {
                "ok": True,
                "action_mode": self.action_mode,
                "instruction": instruction,
                "raw": raw_text,
                "parsed": payload,
                "elapsed_seconds": elapsed,
            }
            trace_row["action"] = payload["action"]
            self._append_trace(trace_row)
        fallback = '{"reasoning":"wait","action":{}}'
        history_instruction = instruction
        if self._unordered_instructions:
            level2 = (
                f"Long-horizon instruction: {self._episode_context.get('task') or ''}\n"
                if self._level2_visible(full_task=True)
                else ""
            )
            numbered = "\n".join(
                (
                    f"{index}. {text}"
                    for index, text in enumerate(self._unordered_instructions, 1)
                )
            )
            history_instruction = f"{level2}Unordered instructions (complete all in any order):\n{numbered}"
        self._history.append(
            (history_instruction, image_b64, raw_text if parsed_ok else fallback)
        )
        action = agent_actions[0]
        if parsed_ok:
            self._last_action_spec = dict(payload["action"])
            release = self._release_action_for(payload["action"])
            if release is not None:
                self._queue.append(release)
        self._stats["actions_emitted"] += 1
        return copy.deepcopy(action)

    def _history_instruction_text(self, instruction: str) -> str:
        if not self._unordered_instructions:
            return instruction
        level2 = (
            f"Long-horizon instruction: {self._episode_context.get('task') or ''}\n"
            if self._level2_visible(full_task=True)
            else ""
        )
        numbered = "\n".join(
            (
                f"{index}. {text}"
                for index, text in enumerate(self._unordered_instructions, 1)
            )
        )
        return (
            f"{level2}Unordered instructions (complete all in any order):\n{numbered}"
        )

    def _forward_hybrid(
        self, *, observation: Any, instruction: str, verbos: bool
    ) -> dict[str, Any]:
        """Evaluate at most two candidates and commit only an accepted one."""
        image_b64 = _encode_image_b64(observation, max_side=self.image_max_side)
        repair_reason: str | None = None
        accepted_payload: dict[str, Any] | None = None
        accepted_memory: dict[str, Any] | None = None
        accepted_action: dict[str, Any] | None = None
        accepted_raw = ""
        accepted_elapsed = 0.0
        accepted_request_kind = "primary"
        repair_attempted = False
        last_error = "candidate rejected"
        for request_index in range(self.semantic_repair_limit + 1):
            if request_index:
                repair_attempted = True
                self._stats["semantic_repair_attempts"] += 1
            raw_text, elapsed = self._call_model(
                image_b64, instruction, repair_reason=repair_reason
            )
            if verbos:
                print(raw_text)
            rejection_kind = "parse"
            try:
                payload = _extract_json_object(raw_text)
                memory = self._validate_hybrid_memory(payload)
                action_spec = self._validate_hybrid_action(payload["action"], memory)
                self._env_spec_to_agent_action(action_spec)
            except MemoryValidationError as exc:
                rejection_kind = "memory"
                self._stats["memory_rejections"] += 1
                last_error = str(exc)
            except SemanticActionError as exc:
                rejection_kind = "semantic"
                self._stats["semantic_rejections"] += 1
                last_error = str(exc)
            except Exception as exc:
                self._stats["parse_failures"] += 1
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                accepted_payload = payload
                accepted_memory = memory
                accepted_action = action_spec
                accepted_raw = raw_text
                accepted_elapsed = elapsed
                accepted_request_kind = "repair" if request_index else "primary"
                if repair_attempted:
                    self._stats["semantic_repair_successes"] += 1
                break
            self._append_trace(
                {
                    "ok": False,
                    "request_kind": "repair" if request_index else "primary",
                    "rejection_kind": rejection_kind,
                    "semantic_rejection_reason": last_error,
                    "memory_committed": False,
                    "action_mode": self.action_mode,
                    "instruction": instruction,
                    "raw": raw_text,
                    "elapsed_seconds": elapsed,
                }
            )
            repair_reason = last_error
        history_instruction = self._history_instruction_text(instruction)
        if (
            accepted_payload is None
            or accepted_memory is None
            or accepted_action is None
        ):
            self._stats["noop_fallbacks"] += 1
            if repair_attempted:
                self._stats["semantic_repair_failures"] += 1
            safe_payload = {
                "reasoning": "safe fallback after rejected response",
                "memory": {
                    "focus": self._working_memory.get("focus")
                    or max(1, self._stage_index),
                    "mode": self._working_memory.get("mode", "VERIFY"),
                    "intent": self._working_memory.get("intent", "wait safely"),
                    "evidence": self._working_memory.get(
                        "evidence", "response rejected"
                    ),
                    "goal_update": None,
                },
                "action": {},
            }
            self._history.append(
                (
                    history_instruction,
                    image_b64,
                    json.dumps(safe_payload, separators=(",", ":")),
                )
            )
            self._stats["actions_emitted"] += 1
            return copy.deepcopy(self._noop_agent_action())
        self._commit_hybrid_memory(accepted_memory)
        self._record_accepted_action(accepted_action, observation, accepted_memory)
        self._append_trace(
            {
                "ok": True,
                "request_kind": accepted_request_kind,
                "memory_committed": True,
                "action_mode": self.action_mode,
                "instruction": instruction,
                "raw": accepted_raw,
                "parsed": accepted_payload,
                "action": accepted_action,
                "elapsed_seconds": accepted_elapsed,
            }
        )
        self._history.append((history_instruction, image_b64, accepted_raw))
        self._last_action_spec = dict(accepted_action)
        release = self._release_action_for(accepted_action, accepted_memory)
        if release is not None:
            self._queue.append(release)
        self._stats["actions_emitted"] += 1
        return copy.deepcopy(self._env_spec_to_agent_action(accepted_action))

    def _current_user_prompt(self, instruction: str) -> tuple[str, bool]:
        request_suffix = SINGLE_ACTION_USER_PROMPT
        if self._unordered_instructions:
            long_horizon = str(self._episode_context.get("task") or "")
            numbered = "\n".join(
                (
                    f"{index}. {text}"
                    for index, text in enumerate(self._unordered_instructions, 1)
                )
            )
            level2 = (
                f"Long-horizon instruction: {long_horizon}\n"
                if self._level2_visible(full_task=True)
                else ""
            )
            unordered_prompt = f"{level2}Unordered instructions (complete all in any order):\n{numbered}\n{request_suffix}"
            if self.full_task_context == "instructions-only":
                return (unordered_prompt, False)
            return (
                f"Persistent episode ledger (trusted scheduler context):\n{self._long_range_summary()}\n{unordered_prompt}",
                True,
            )
        if self.full_task_context == "instructions-only":
            if self._episode_context:
                if self._episode_context.get("episode_type") == "isolated_subtask":
                    level2 = (
                        f"Long-horizon instruction: {self._isolated_task}\n"
                        if self._isolated_task and self._level2_visible(full_task=False)
                        else ""
                    )
                    return (
                        f"{level2}Current instruction: {instruction}\n{request_suffix}",
                        False,
                    )
                long_horizon = str(self._episode_context.get("task") or "")
                level2 = (
                    f"Long-horizon instruction: {long_horizon}\n"
                    if self._level2_visible(full_task=True)
                    else ""
                )
                return (
                    f"{level2}Current instruction ({self._stage_index}/{self._stage_count}): {instruction}\n{request_suffix}",
                    False,
                )
            if self._isolated_task and self._level2_visible(full_task=False):
                return (
                    f"Long-horizon instruction: {self._isolated_task}\nCurrent instruction: {instruction}\n{request_suffix}",
                    False,
                )
            return (f"Current instruction: {instruction}\n{request_suffix}", False)
        full_task = self._episode_context.get("episode_type") != "isolated_subtask"
        long_horizon = str(
            self._episode_context.get("task") or self._isolated_task or ""
        )
        level2 = (
            f"Long-horizon instruction: {long_horizon}\n"
            if long_horizon and self._level2_visible(full_task=full_task)
            else ""
        )
        return (
            f"Persistent episode ledger (trusted scheduler context):\n{self._long_range_summary()}\n{level2}Current Level-1 instruction: {instruction}\n{request_suffix}",
            True,
        )

    def _call_model(
        self, image_b64: str, instruction: str, *, repair_reason: str | None = None
    ) -> tuple[str, float]:
        user_prompt_text, scheduler_context_sent = self._current_user_prompt(
            instruction
        )
        if self._hybrid_enabled:
            user_prompt_text = f"{user_prompt_text}\n{self._hybrid_context_text()}\nReturn the strict {self._memory_schema_version} JSON object now."
        if repair_reason is not None:
            strategy_clause = ""
            user_prompt_text = f"{user_prompt_text}\nThe previous candidate for this same frame was rejected before execution: {repair_reason}. Return one materially different, non-empty action with valid memory.{strategy_clause} This is the only repair attempt."
        self._last_user_prompt_text = user_prompt_text
        self._last_scheduler_context_sent = scheduler_context_sent
        if self.api_format == "gemini":
            return self._call_gemini_model(image_b64, user_prompt_text)
        if self.api_format == "responses":
            return self._call_responses_model(image_b64, user_prompt_text)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt}
        ]
        for past_instruction, past_image, past_output in self._history:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{past_image}"
                            },
                        },
                        {
                            "type": "text",
                            "text": f"Instruction: {past_instruction}\nPrevious step. Reply was already consumed.",
                        },
                    ],
                }
            )
            messages.append({"role": "assistant", "content": past_output})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": user_prompt_text},
                ],
            }
        )
        started = time.monotonic()
        completion = None
        for attempt in range(self.max_retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **_completion_temperature_kwargs(self.model, self.temperature),
                    **_completion_token_kwargs(self.model, self.max_tokens),
                    **_completion_reasoning_kwargs(
                        self.reasoning_effort, self.thinking_mode
                    ),
                )
                break
            except Exception as exc:
                retryable = _is_retryable_api_error(exc)
                if not retryable or attempt >= self.max_retries:
                    raise
                self._stats["request_retries"] += 1
                time.sleep(min(8.0, 0.5 * 2**attempt))
        assert completion is not None
        elapsed = round(time.monotonic() - started, 3)
        self._stats["model_calls"] += 1
        content = completion.choices[0].message.content or ""
        return (content, elapsed)

    def _responses_input(self, image_b64: str, user_prompt_text: str) -> list[dict]:
        def observation(image, text):
            return {"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"},
                {"type": "input_text", "text": text},
            ]}

        items = []
        for instruction, image, output in self._history:
            items.append(observation(image, f"Instruction: {instruction}\nPrevious step. Reply was already consumed."))
            items.append({"role": "assistant", "content": output})
        items.append(observation(image_b64, user_prompt_text))
        return items

    def _call_responses_model(self, image_b64: str, user_prompt_text: str) -> tuple[str, float]:
        started = time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                kwargs = {}
                if self.reasoning_effort is not None:
                    kwargs["reasoning"] = {"effort": self.reasoning_effort}
                with self.client.responses.create(
                    model=self.model,
                    instructions=self._system_prompt,
                    input=self._responses_input(image_b64, user_prompt_text),
                    max_output_tokens=self.max_tokens,
                    temperature=self.temperature,
                    store=False,
                    stream=True,
                    **kwargs,
                ) as stream:
                    chunks = []
                    completed = None
                    for event in stream:
                        if event.type == "response.output_text.delta":
                            chunks.append(event.delta)
                        elif event.type == "response.completed":
                            completed = event.response
                        elif event.type in {"response.failed", "response.incomplete", "error"}:
                            event_data = event.model_dump()
                            error = (event_data.get("response") or {}).get("error") or event_data
                            error_class = (
                                _RetryableResponsesError
                                if error.get("code") in {"upstream_error", "server_error", "rate_limit_exceeded"}
                                else RuntimeError
                            )
                            raise error_class(f"Responses stream error: {_redact_secret(event.model_dump_json(), self.api_key)}")
                    if completed is None:
                        raise _RetryableResponsesError("Responses stream ended without response.completed")
                    data = completed.model_dump()
                    self._response_parameters = {k: data.get(k) for k in (
                        "model", "temperature", "max_output_tokens", "reasoning", "usage", "status"
                    )}
                    if data.get("model") != self.model:
                        raise RuntimeError(f"Requested model {self.model}, service returned {data.get('model')}")
                    content = "".join(chunks)
                    if not content:
                        content = "".join(
                            part.get("text", "") for item in data.get("output", [])
                            for part in (item.get("content") or []) if part.get("type") == "output_text"
                        )
                    if not content:
                        raise RuntimeError("Responses completed without output text")
                break
            except Exception as exc:
                retryable = _is_retryable_responses_error(exc)
                if not retryable or attempt >= self.max_retries:
                    raise
                self._stats["request_retries"] += 1
                time.sleep(min(8.0, 0.5 * 2**attempt))
        self._stats["model_calls"] += 1
        return content, round(time.monotonic() - started, 3)

    def _discover_gemini_model(self) -> str:
        models_url = _build_gemini_models_url(self.base_url)
        try:
            response = self.client.get(models_url, params={"key": self.api_key})
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Failed to list models at {_redact_secret(models_url, self.api_key)}: "
                f"{_redact_secret(str(exc), self.api_key)}"
            ) from None
        if not response.is_success:
            raise RuntimeError(
                f"Failed to list models at {_redact_secret(models_url, self.api_key)} "
                f"(HTTP {response.status_code}): {_redact_secret(response.text[:300], self.api_key)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid JSON from models endpoint {_redact_secret(models_url, self.api_key)}"
            ) from exc
        models = payload.get("models") if isinstance(payload, Mapping) else None
        if isinstance(models, list):
            for entry in models:
                if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
                    name = entry["name"].removeprefix("models/").strip()
                    if name:
                        return name
        raise RuntimeError(f"No models available at {self.base_url}")

    def _build_gemini_payload(
        self, image_b64: str, user_prompt_text: str
    ) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        for past_instruction, past_image, past_output in self._history:
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": past_image,
                            }
                        },
                        {
                            "text": (
                                f"Instruction: {past_instruction}\n"
                                "Previous step. Reply was already consumed."
                            )
                        },
                    ],
                }
            )
            contents.append(
                {
                    "role": "model",
                    "parts": [{"text": past_output}],
                }
            )
        contents.append(
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": image_b64,
                        }
                    },
                    {"text": user_prompt_text},
                ],
            }
        )
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": _gemini_generation_config(
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                thinking_mode=self.thinking_mode,
            ),
        }
        if self._system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": self._system_prompt}]
            }
        return payload

    def _call_gemini_model(
        self, image_b64: str, user_prompt_text: str
    ) -> tuple[str, float]:
        endpoint = _build_gemini_endpoint(self.base_url, self.model)
        payload = self._build_gemini_payload(image_b64, user_prompt_text)
        started = time.monotonic()
        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(
                    endpoint,
                    params={"key": self.api_key},
                    headers={"Content-Type": "application/json"},
                    json=payload,
                )
                if not response.is_success:
                    preview = _redact_secret(response.text[:500], self.api_key)
                    message = (
                        f"Gemini HTTP {response.status_code} at "
                        f"{_redact_secret(endpoint, self.api_key)}: {preview}"
                    )
                    if (
                        response.status_code in {408, 409, 429}
                        or response.status_code >= 500
                    ):
                        raise _RetryableGeminiError(message)
                    raise RuntimeError(message)
                break
            except _RetryableGeminiError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(str(exc)) from None
                self._stats["request_retries"] += 1
                time.sleep(min(8.0, 0.5 * 2**attempt))
            except httpx.HTTPError as exc:
                retryable = _is_retryable_httpx_error(exc)
                message = (
                    f"Gemini request failed ({type(exc).__name__}): "
                    f"{_redact_secret(str(exc), self.api_key)}"
                )
                if not retryable or attempt >= self.max_retries:
                    raise RuntimeError(message) from None
                self._stats["request_retries"] += 1
                time.sleep(min(8.0, 0.5 * 2**attempt))
        assert response is not None
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("Gemini endpoint returned a non-JSON response") from exc
        if not isinstance(data, Mapping):
            raise RuntimeError("Gemini endpoint returned an invalid JSON response")
        if "error" in data and not data.get("candidates"):
            err_text = _redact_secret(
                json.dumps(data["error"], ensure_ascii=False), self.api_key
            )
            raise RuntimeError(f"Gemini API error: {err_text}")
        elapsed = round(time.monotonic() - started, 3)
        self._stats["model_calls"] += 1
        return (_extract_gemini_text(data), elapsed)

    def _payload_to_single_agent_action(
        self, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        unexpected = sorted(set(payload) - {"reasoning", "action"})
        if unexpected:
            raise ValueError(f"unexpected top-level keys: {', '.join(unexpected)}")
        action_spec = payload.get("action")
        if not isinstance(action_spec, Mapping):
            raise ValueError("payload.action must be an object")
        return self._env_spec_to_agent_action(action_spec)

    def _env_spec_to_agent_action(
        self, action_spec: Mapping[str, Any]
    ) -> dict[str, Any]:
        action_spec = self._normalize_action_spec(action_spec)
        env_action = self.env.env.action_space.no_op(batch_shape=(1,))
        for key in BUTTON_KEYS:
            if key not in action_spec:
                continue
            if key not in env_action:
                continue
            env_action[key] = np.asarray([_as_bool_int(action_spec[key])])
        camera = action_spec.get("camera", [0.0, 0.0])
        if not isinstance(camera, (list, tuple, np.ndarray)) or len(camera) != 2:
            raise ValueError("camera must be a length-2 sequence")
        yaw = float(
            np.clip(float(camera[0]), -self.camera_max_abs, self.camera_max_abs)
        )
        pitch = float(
            np.clip(float(camera[1]), -self.camera_max_abs, self.camera_max_abs)
        )
        env_action["camera"] = np.asarray([[pitch, yaw]], dtype=np.float32)
        return self.env.env_action_to_agent_action(env_action)

    def _noop_agent_action(self) -> dict[str, Any]:
        env_action = self.env.env.action_space.no_op(batch_shape=(1,))
        return self.env.env_action_to_agent_action(env_action)

    def _append_trace(self, row: MutableMapping[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(row)
        row["model"] = self.model
        row["api_format"] = self.api_format
        row["server_parameters"] = dict(self._response_parameters)
        row["prompt_profile"] = self.prompt_profile
        row["prompt_sha256"] = self.prompt_sha256
        row["prompt_text"] = self._system_prompt
        row["full_task_context"] = self.full_task_context
        row["level2_context_mode"] = self.level2_context_mode
        row["working_memory_mode"] = self.working_memory_mode
        row["memory_schema_version"] = self._memory_schema_version
        row["semantic_repair_limit"] = self.semantic_repair_limit
        row["temperature_requested"] = self.temperature
        row["temperature_sent"] = self.stats["temperature_sent"]
        row["reasoning_effort_requested"] = self.reasoning_effort
        row["reasoning_effort_sent"] = self.reasoning_effort
        row["thinking_mode_requested"] = self.thinking_mode
        row["thinking_mode_sent"] = (
            None if self.thinking_mode == "default" else self.thinking_mode
        )
        row["completion_token_field"] = _completion_token_field(
            self.model, self.api_format
        )
        row["max_tokens"] = self.max_tokens
        row["timeout"] = self.timeout
        row["working_memory"] = copy.deepcopy(self._working_memory)
        row["effect_memory"] = copy.deepcopy(self._runtime_effect_memory)
        row["user_prompt_text"] = self._last_user_prompt_text
        row["scheduler_context_sent"] = self._last_scheduler_context_sent
        row["objective_order_mode"] = self._episode_context.get("objective_order_mode")
        row["unordered_instructions"] = list(self._unordered_instructions)
        row["persistent_episode_summary"] = self._long_range_summary()
        row["ts"] = time.time()
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
