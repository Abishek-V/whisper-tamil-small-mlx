"""Convert a Whisper fine-tune (transformers, PyTorch) to mlx-whisper's format.

Changes made to the original weights, and nothing else:
- parameter names: transformers' names -> mlx-whisper's (which follow OpenAI's Whisper code);
- the two encoder conv weights: transposed from torch (out, in, k) to MLX (out, k, in);
- dtype: float32 -> float16 (or 8-bit / 4-bit quantised, see `quantize`);
- dropped `proj_out.weight`: it is tied to (identical to) the decoder's token embedding,
  which is checked before dropping it;
- the encoder's trained position table is stored as `encoder._positional_embedding` (float16,
  never quantised). mlx-whisper normally computes Whisper's sinusoidal positions instead; its
  load_model() puts this table in their place. vasista22's trained tables differ from the
  sinusoids (by up to 0.011 for Tamil medium, 0.016 for Tamil small), and in the padding
  after short clips that changes the encoder's output a lot, so it is kept.
  `keep_positions=False` drops it.

The model's dimensions come from its own config.json, so any Whisper size converts.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

_RENAMES = [
    (r"^model\.", ""),
    (r"\.layers\.", ".blocks."),
    (r"\.self_attn_layer_norm\.", ".attn_ln."),
    (r"\.encoder_attn_layer_norm\.", ".cross_attn_ln."),
    (r"\.final_layer_norm\.", ".mlp_ln."),
    (r"\.self_attn\.", ".attn."),
    (r"\.encoder_attn\.", ".cross_attn."),
    (r"\.q_proj\.", ".query."),
    (r"\.k_proj\.", ".key."),
    (r"\.v_proj\.", ".value."),
    (r"\.out_proj\.", ".out."),
    (r"\.fc1\.", ".mlp1."),
    (r"\.fc2\.", ".mlp2."),
    (r"^encoder\.layer_norm\.", "encoder.ln_post."),
    (r"^decoder\.layer_norm\.", "decoder.ln."),
    (r"^decoder\.embed_tokens\.weight$", "decoder.token_embedding.weight"),
    (r"^decoder\.embed_positions\.weight$", "decoder.positional_embedding"),
]
_SKIPPED = ("proj_out.weight", "model.encoder.embed_positions.weight")
POSITIONS = "encoder._positional_embedding"  # where mlx-whisper's encoder keeps its positions
INFO_FILE = "conversion.json"  # written next to the weights; not part of a release folder


def rename(name: str) -> str | None:
    """The mlx-whisper name of a transformers Whisper parameter, or None to drop it."""
    if name in _SKIPPED:
        return None
    for pattern, repl in _RENAMES:
        name = re.sub(pattern, repl, name)
    return name


def dimensions(config) -> dict:
    """mlx-whisper's ModelDimensions from a transformers WhisperConfig."""
    return {
        "n_mels": config.num_mel_bins,
        "n_audio_ctx": config.max_source_positions,
        "n_audio_state": config.d_model,
        "n_audio_head": config.encoder_attention_heads,
        "n_audio_layer": config.encoder_layers,
        "n_vocab": config.vocab_size,
        "n_text_ctx": config.max_target_positions,
        "n_text_state": config.d_model,
        "n_text_head": config.decoder_attention_heads,
        "n_text_layer": config.decoder_layers,
    }


def mlx_weights(state: dict, dims: dict, dtype, keep_positions: bool = True) -> dict:
    """mlx-whisper weights (name -> mx.array of `dtype`) from a transformers state dict."""
    import mlx.core as mx
    import torch
    from mlx.utils import tree_flatten
    from mlx_whisper.whisper import ModelDimensions, Whisper

    if not torch.equal(state["proj_out.weight"], state["model.decoder.embed_tokens.weight"]):
        raise RuntimeError("proj_out is not tied to the token embedding; cannot drop it")
    weights = {}
    for name, tensor in state.items():
        key = rename(name)
        if key is None:
            continue
        array = tensor.detach().cpu().numpy()
        if re.search(r"conv[12]\.weight$", key):
            array = array.transpose(0, 2, 1)  # torch (out, in, k) -> mlx (out, k, in)
        weights[key] = mx.array(array).astype(dtype)
    expected = {k for k, _ in tree_flatten(Whisper(ModelDimensions(**dims)).parameters())}
    expected.discard("alignment_heads")  # an mlx-whisper default, not a weight
    if expected != set(weights):
        missing, extra = sorted(expected - set(weights)), sorted(set(weights) - expected)
        raise RuntimeError(f"unexpected layout: missing {missing[:5]}, extra {extra[:5]}")
    if keep_positions:
        table = state["model.encoder.embed_positions.weight"].detach().cpu().numpy()
        if table.shape != (dims["n_audio_ctx"], dims["n_audio_state"]):
            raise RuntimeError(f"unexpected position table shape {table.shape}")
        weights[POSITIONS] = mx.array(table).astype(dtype)
    return weights


def positions_vs_sinusoids(state: dict, dims: dict) -> float:
    """Largest absolute difference between the trained position table and the sinusoids
    mlx-whisper would compute instead (0 would mean dropping the table changes nothing)."""
    import numpy as np
    from mlx_whisper.whisper import sinusoids

    table = state["model.encoder.embed_positions.weight"].detach().cpu().float().numpy()
    return float(np.abs(table - np.array(sinusoids(dims["n_audio_ctx"],
                                                   dims["n_audio_state"]))).max())


def download_source(repo: str, revision: str, weights_file: str = "pytorch_model.bin") -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision,
                                  allow_patterns=["*.json", "*.txt", weights_file]))


def convert_model(model, out: Path, keep_positions: bool = True, info: dict | None = None) -> Path:
    """Write an fp16 mlx-whisper copy of a transformers WhisperForConditionalGeneration."""
    import mlx.core as mx

    dims = dimensions(model.config)
    state = model.state_dict()
    weights = mlx_weights(state, dims, mx.float16, keep_positions)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    (out / "config.json").write_text(json.dumps({**dims, "model_type": "whisper"}, indent=4))
    record = {**(info or {}), "dims": dims, "keep_positions": keep_positions,
              "positions_max_abs_diff_vs_sinusoids": positions_vs_sinusoids(state, dims),
              "parameters": sum(int(t.numel()) for k, t in state.items()
                                if k != "proj_out.weight")}
    (out / INFO_FILE).write_text(json.dumps(record, indent=2))
    return out


def convert(out: Path, repo: str, revision: str, weights_file: str = "pytorch_model.bin",
            keep_positions: bool = True) -> Path:
    """Download `repo` at `revision` (PyTorch weights) and write an fp16 mlx-whisper copy to
    `out`. Needs the `convert` extra (torch, transformers) and network the first time."""
    import torch
    from transformers import WhisperForConditionalGeneration

    source = download_source(repo, revision, weights_file)
    model = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    return convert_model(model, out, keep_positions,
                         info={"source": repo, "revision": revision})


def quantize(src: Path, out: Path, bits: int, group_size: int = 64) -> Path:
    """Quantise an fp16 mlx-whisper folder to `bits` (8 or 4), the way mlx-examples'
    whisper/convert.py does: every Linear and Embedding layer, in groups of `group_size`."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_whisper.load_models import load_model

    model = load_model(str(src), mx.float16)
    nn.quantize(model, group_size=group_size, bits=bits)
    weights = dict(tree_flatten(model.parameters()))
    weights.pop("alignment_heads", None)
    # The position table is not a parameter (mlx skips names starting with "_"): carry it over.
    source_weights = mx.load(str(src / "weights.safetensors"))
    if POSITIONS in source_weights:
        weights[POSITIONS] = source_weights[POSITIONS]
    config = json.loads((src / "config.json").read_text())
    config["quantization"] = {"group_size": group_size, "bits": bits}
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    (out / "config.json").write_text(json.dumps(config, indent=4))
    return out


def compare(a: Path, b: Path) -> dict:
    """Largest absolute difference over the tensors two mlx-whisper folders share, the names
    only one of them has, and whether every shared tensor is bit-identical."""
    import mlx.core as mx

    wa, wb = mx.load(str(a / "weights.safetensors")), mx.load(str(b / "weights.safetensors"))
    shared = sorted(set(wa) & set(wb))
    if not shared:
        raise RuntimeError("the two folders share no parameters")
    diff, identical = 0.0, True
    for k in shared:
        if wa[k].dtype != wb[k].dtype or wa[k].shape != wb[k].shape:
            identical = False
            continue
        if not mx.array_equal(wa[k], wb[k]).item():
            identical = False
        if mx.issubdtype(wa[k].dtype, mx.floating):
            d = mx.max(mx.abs(wa[k].astype(mx.float32) - wb[k].astype(mx.float32))).item()
            diff = max(diff, d)
    return {"shared": len(shared), "max_abs_diff": diff, "bit_identical": identical,
            "only_in_a": sorted(set(wa) - set(wb)), "only_in_b": sorted(set(wb) - set(wa))}


def copy_model(src: Path, out: Path) -> Path:
    """Copy only the files mlx-whisper reads (config.json, weights.safetensors)."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "weights.safetensors"):
        shutil.copy2(src / name, out / name)
    return out
