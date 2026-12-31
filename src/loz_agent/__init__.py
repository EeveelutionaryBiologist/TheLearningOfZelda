"""Agent-side neural network models, policies, Hippocampus, Cortex, and recurrent PPO."""
from __future__ import annotations

from .cortex import (
    AlgorithmicCortex,
    Cortex,
    CortexDecision,
    EpisodeRunResult,
    TwoLayerPolicy,
    run_two_layer_episode,
)
from .hippocampus import (
    DecisionRecord,
    Hippocampus,
    HippocampusSnapshot,
    LocationKey,
    ObjectiveLedger,
    RoomMemory,
    WakeTrigger,
    extract_geometry_landmarks,
)
from .llm_cortex import (
    CortexValidationError,
    GeminiClient,
    LLMTransportError,
    OllamaClient,
    OllamaConfig,
    OllamaCortex,
    OllamaCortexStats,
    OllamaError,
    OpenAICompatClient,
    build_response_schema,
    build_system_prompt,
    build_user_prompt,
    encode_rgb_png_b64,
    load_dotenv_secret,
    parse_cortex_response,
    resolve_ollama_config,
)
from .model import (
    ControlNet,
    ModelConfig,
    configure_device,
    obs_to_torch,
)
from .ppo import (
    PPOConfig,
    TorchPolicy,
    compute_gae,
    evaluate_policy,
    load_checkpoint,
    load_checkpoint_policy,
    save_checkpoint,
    train_ppo,
)

__all__ = [
    "AlgorithmicCortex",
    "ControlNet",
    "Cortex",
    "CortexDecision",
    "DecisionRecord",
    "EpisodeRunResult",
    "Hippocampus",
    "HippocampusSnapshot",
    "LocationKey",
    "ModelConfig",
    "ObjectiveLedger",
    "PPOConfig",
    "RoomMemory",
    "TorchPolicy",
    "TwoLayerPolicy",
    "WakeTrigger",
    "compute_gae",
    "configure_device",
    "evaluate_policy",
    "load_checkpoint",
    "load_checkpoint_policy",
    "obs_to_torch",
    "run_two_layer_episode",
    "save_checkpoint",
    "train_ppo",
]
