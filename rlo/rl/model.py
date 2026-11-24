"""Local-only Qwen inference and LoRA construction. Written, not executed.

Heavy dependencies are imported only inside explicitly called operations. A guard
must check the separately approved run scope/deadline before model work starts.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any, Callable


@dataclass(frozen=True)
class ModelSpec:
    local_path: str
    revision: str
    chat_template_sha256: str
    context_limit: int = 16384
    manifest_sha256: str | None = None


@dataclass(frozen=True)
class LoRASettings:
    rank: int = 32
    alpha: int = 64
    seed: int = 20260912
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )


@dataclass(frozen=True)
class GeneratedTurn:
    text: str
    token_ids: list[int]
    ended_with_eos: bool


def escape_control_tokens(text: str) -> str:
    """Prevent question/evidence strings from injecting Qwen role delimiters."""
    return text.replace("<|", "＜|").replace("|>", "|＞")


def verify_model_manifest(path: Path, spec: ModelSpec, guard: Callable[[], None]) -> None:
    """Bind a reviewed revision record to the exact local model/tokenizer files."""
    guard()
    if not isinstance(spec.manifest_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", spec.manifest_sha256):
        raise ValueError("The approved model manifest's SHA256 is required")
    manifest_bytes = (path / "model_manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != spec.manifest_sha256:
        raise ValueError("Local model manifest differs from the approved manifest digest")
    manifest = json.loads(manifest_bytes)
    if (manifest.get("repo_id") != "Qwen/Qwen3-4B-Instruct-2507"
            or manifest.get("revision") != spec.revision):
        raise ValueError("Local model manifest does not match the approved repository and revision")
    hashes = manifest.get("files")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Model manifest must enumerate local files and their SHA256 values")
    required = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    for candidate in path.rglob("*"):
        if candidate.is_file() and (candidate.suffix == ".safetensors"
                                    or candidate.name.startswith("tokenizer")
                                    or candidate.name.endswith(".jinja")
                                    or candidate.name.endswith(".index.json")
                                    or candidate.name == "generation_config.json"):
            required.add(candidate.relative_to(path).as_posix())
    if not any(name.endswith(".safetensors") for name in required):
        raise ValueError("The approved local snapshot must contain safetensors weights")
    if not required.issubset(hashes):
        raise ValueError("Model manifest omits required weight/tokenizer/config files")
    for name, expected_digest in sorted(hashes.items()):
        relative = PurePosixPath(name)
        if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                or "\\" in name or name == "model_manifest.json"):
            raise ValueError("Manifest file paths must be safe relative paths")
        candidate = (path / name).resolve()
        if not candidate.is_relative_to(path.resolve()) or not candidate.is_file():
            raise ValueError("Manifest files must exist inside the materialized local snapshot")
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            raise ValueError("Malformed file SHA256 in model manifest")
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                guard()
                digest.update(chunk)
        if digest.hexdigest() != expected_digest:
            raise ValueError(f"Local model file differs from its approved digest: {name}")


def adapter_digest(model: Any, *, trainable_only: bool = True) -> str:
    """Hash LoRA tensors, optionally including frozen evaluation adapters."""
    import torch

    digest = hashlib.sha256()
    found = False
    for name, parameter in sorted(model.named_parameters()):
        if trainable_only and not parameter.requires_grad:
            continue
        if not trainable_only and "lora_" not in name:
            continue
        if "lora_" not in name:
            raise ValueError(f"Unexpected trainable non-LoRA parameter: {name}")
        found = True
        value = parameter.detach().contiguous().cpu()
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    if not found:
        raise ValueError("No trainable LoRA parameters were found")
    return digest.hexdigest()


class LocalQwenModel:
    """One local, single-GPU model shared by rollouts and the TRL trainer."""

    def __init__(self, model: Any, tokenizer: Any, spec: ModelSpec,
                 guard: Callable[[], None], temperature: float = 1.0):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("A finite positive sampling temperature is required")
        self.model, self.tokenizer, self.spec = model, tokenizer, spec
        self.guard, self.temperature = guard, temperature
        self.context_limit = spec.context_limit
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        for marker in ("<|im_start|>", "<|im_end|>"):
            ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != marker:
                raise ValueError("Unexpected Qwen tokenizer role-token contract")
        if tokenizer.eos_token_id != self.im_end_id:
            raise ValueError("Qwen tokenizer EOS must be <|im_end|>")

    def start(self, messages: list[dict[str, str]]) -> list[int]:
        clean = [{"role": row["role"], "content": escape_control_tokens(row["content"])}
                 for row in messages]
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("Initial conversation must end with the question's user message")
        # Transformers 5 defaults return_dict=True (a BatchEncoding); we need the
        # plain token-ID list, so request it explicitly.
        ids = self.tokenizer.apply_chat_template(
            clean, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=False,
        )
        if not isinstance(ids, list) or not ids or len(ids) >= self.context_limit:
            raise ValueError("Initial prompt exceeds the approved context or has invalid tokens")
        return ids

    def encode_environment(self, text: str, *, previous_ids: list[int]) -> list[int]:
        """Return masked environment turn + next assistant prefix.

        Keep generated token IDs unchanged. Closing an unfinished assistant turn
        is an environment action, so the added closing delimiter receives mask 0.
        """
        if not previous_ids:
            raise ValueError("Previous token IDs are required to close the preceding turn")
        close = "" if previous_ids[-1] == self.im_end_id else "<|im_end|>"
        suffix = (close + "\n<|im_start|>user\n" + escape_control_tokens(text)
                  + "<|im_end|>\n<|im_start|>assistant\n")
        return self.tokenizer.encode(suffix, add_special_tokens=False)

    def generate(self, prefix_ids: list[int], max_new_tokens: int, seed: int) -> GeneratedTurn:
        self.guard()
        if not prefix_ids or max_new_tokens <= 0:
            raise ValueError("Generation needs a nonempty prefix and positive allowance")
        if len(prefix_ids) + max_new_tokens > self.context_limit:
            raise ValueError("Generation would exceed the approved context; no hidden truncation")
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        guard = self.guard

        class GuardEachToken(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                guard()  # Raises on expired authority, request budget, or deadline.
                return False

        device = next(self.model.parameters()).device
        if device.type != "cuda":
            raise ValueError("This candidate runner requires the separately approved CUDA GPU")
        was_training = self.model.training
        old_cache = self.model.config.use_cache
        self.model.eval()
        self.model.config.use_cache = True
        try:
            with torch.random.fork_rng(devices=[device.index or 0]), torch.no_grad():
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                generated = self.model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    generation_config=GenerationConfig(
                        do_sample=True, temperature=self.temperature, top_p=1.0, top_k=0,
                        repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                        eos_token_id=self.im_end_id, pad_token_id=self.tokenizer.pad_token_id,
                        use_cache=True, num_return_sequences=1,
                    ),
                    stopping_criteria=StoppingCriteriaList([GuardEachToken()]),
                )
                new_ids = generated[0, len(prefix_ids):].tolist()
        finally:
            self.model.config.use_cache = old_cache
            self.model.train(was_training)
        if not new_ids or len(new_ids) > max_new_tokens:
            raise RuntimeError("Generation violated its token allowance")
        return GeneratedTurn(
            text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
            token_ids=new_ids,
            ended_with_eos=new_ids[-1] == self.im_end_id,
        )


def load_local_model(spec: ModelSpec, *, guard: Callable[[], None],
                     lora: LoRASettings | None = None,
                     adapter_path: str | None = None,
                     temperature: float = 1.0) -> LocalQwenModel:
    """Load already-approved local files only; never download or trust remote code.

    `lora` creates a fresh trainable adapter. `adapter_path` loads a frozen local
    adapter for evaluation. Neither argument means the untouched frozen base.
    Revision and template digest must be filled from the approved model manifest.
    """
    guard()
    if lora is not None and adapter_path is not None:
        raise ValueError("Choose fresh training initialization or frozen evaluation adapter")
    path = Path(spec.local_path).expanduser().resolve()
    if not path.is_dir() or not re.fullmatch(r"[0-9a-f]{40}", spec.revision):
        raise ValueError("Existing local model directory and immutable 40-digit revision required")
    if not re.fullmatch(r"[0-9a-f]{64}", spec.chat_template_sha256):
        raise ValueError("Pinned chat-template SHA256 required before loading")
    if spec.context_limit != 16384:
        raise ValueError("Changing the 16K candidate context requires a recipe revision")
    verify_model_manifest(path, spec, guard)
    metadata = json.loads((path / "config.json").read_text())
    if metadata.get("model_type") != "qwen3":
        raise ValueError("Local model architecture must be qwen3")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one approved CUDA GPU to this process")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The proposed recipe requires native bf16 support")
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    template = tokenizer.chat_template
    if not isinstance(template, str):
        raise ValueError("Expected one explicit pinned Qwen chat template")
    if hashlib.sha256(template.encode()).hexdigest() != spec.chat_template_sha256:
        raise ValueError("Chat template does not match the approved model manifest")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    guard()
    model = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0")
    if lora is not None:
        from peft import LoraConfig, get_peft_model

        set_seed(lora.seed)
        model = get_peft_model(model, LoraConfig(
            r=lora.rank, lora_alpha=lora.alpha, lora_dropout=0.0,
            target_modules=list(lora.target_modules), bias="none",
            task_type="CAUSAL_LM", init_lora_weights=True,
        ))
        model.enable_input_require_grads()
        model.config.use_cache = False
        adapter_digest(model)  # Reject unintended trainable base parameters.
    elif adapter_path is not None:
        from peft import PeftModel

        adapter = Path(adapter_path).expanduser().resolve()
        if not adapter.is_dir() or not (adapter / "adapter_model.safetensors").is_file():
            raise ValueError("Evaluation adapter must already exist as local safetensors")
        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False, local_files_only=True,
        )
    if lora is None:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    model.eval()
    return LocalQwenModel(model, tokenizer, spec, guard, temperature)
