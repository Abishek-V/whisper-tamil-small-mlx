"""The conversion on a tiny random Whisper: the MLX copy must compute what PyTorch computes.
This checks the renames, the conv transposes, the tied output layer and the position table
for any model size, without downloading anything."""

import json

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_unflatten
from synthetic import tiny_whisper

from indic_whisper_mlx.convert import (
    INFO_FILE,
    POSITIONS,
    compare,
    convert_model,
    dimensions,
    mlx_weights,
    quantize,
    rename,
)

TOKENS = [50258, 50305, 50359, 50363, 220, 1234, 5678]  # sot, a language, transcribe, ...


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (3000, 80)).astype(np.float32)


def _torch_logits(model, mel):
    with torch.no_grad():
        return model(input_features=torch.from_numpy(mel.T[None].copy()),
                     decoder_input_ids=torch.tensor([TOKENS])).logits[0].numpy()


def _mlx_logits(model, mel, dtype):
    enc = model.encoder(mx.array(mel)[None].astype(dtype))
    return np.array(model.decoder(mx.array([TOKENS]), enc)[0][0].astype(mx.float32))


def test_rename_table():
    assert rename("model.encoder.layers.3.self_attn.q_proj.weight") == \
        "encoder.blocks.3.attn.query.weight"
    assert rename("model.decoder.layers.0.encoder_attn_layer_norm.bias") == \
        "decoder.blocks.0.cross_attn_ln.bias"
    assert rename("model.decoder.embed_positions.weight") == "decoder.positional_embedding"
    assert rename("proj_out.weight") is None
    assert rename("model.encoder.embed_positions.weight") is None  # stored apart


def test_float32_conversion_matches_pytorch():
    from mlx_whisper.whisper import ModelDimensions, Whisper

    pt = tiny_whisper()
    dims = dimensions(pt.config)
    weights = mlx_weights(pt.state_dict(), dims, mx.float32)
    model = Whisper(ModelDimensions(**dims), mx.float32)
    model.update(tree_unflatten(list(weights.items())))
    # update() also sets the non-parameter position table, as mlx-whisper's load_model does.
    assert mx.array_equal(model.encoder._positional_embedding, weights[POSITIONS]).item()
    mel = _inputs()
    a, b = _torch_logits(pt, mel), _mlx_logits(model, mel, mx.float32)
    assert np.abs(a - b).max() < 1e-3
    assert (a.argmax(-1) == b.argmax(-1)).all()


def test_dropping_the_table_changes_the_output():
    from mlx_whisper.whisper import ModelDimensions, Whisper

    pt = tiny_whisper()
    dims = dimensions(pt.config)
    model = Whisper(ModelDimensions(**dims), mx.float32)
    model.update(tree_unflatten(list(mlx_weights(pt.state_dict(), dims, mx.float32,
                                                 keep_positions=False).items())))
    mel = _inputs()
    assert np.abs(_torch_logits(pt, mel) - _mlx_logits(model, mel, mx.float32)).max() > 1e-2


def test_untied_output_layer_is_refused():
    pt = tiny_whisper()
    state = dict(pt.state_dict())
    state["proj_out.weight"] = state["proj_out.weight"].clone() + 1
    with pytest.raises(RuntimeError, match="not tied"):
        mlx_weights(state, dimensions(pt.config), mx.float32)


def test_folder_round_trip_fp16_and_quantised(tmp_path):
    from mlx_whisper.load_models import load_model

    pt = tiny_whisper()
    out = convert_model(pt, tmp_path / "fp16", info={"source": "test"})
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_audio_state"] == 64 and cfg["n_text_layer"] == 2
    info = json.loads((out / INFO_FILE).read_text())
    assert info["positions_max_abs_diff_vs_sinusoids"] > 0.01
    model = load_model(str(out), mx.float16)
    stored = mx.load(str(out / "weights.safetensors"))[POSITIONS]
    assert mx.array_equal(model.encoder._positional_embedding, stored).item()
    mel = _inputs()
    assert np.abs(_torch_logits(pt, mel) - _mlx_logits(model, mel, mx.float16)).max() < 0.05

    q = quantize(out, tmp_path / "8bit", 8)
    qcfg = json.loads((q / "config.json").read_text())
    assert qcfg["quantization"] == {"group_size": 64, "bits": 8}
    qmodel = load_model(str(q), mx.float16)
    assert mx.array_equal(qmodel.encoder._positional_embedding, stored).item()
    assert (_mlx_logits(qmodel, mel, mx.float16).argmax(-1)
            == _torch_logits(pt, mel).argmax(-1)).mean() > 0.8

    same = compare(out, out)
    assert same["bit_identical"] and same["max_abs_diff"] == 0.0
    again = convert_model(tiny_whisper(), tmp_path / "again")
    assert compare(out, again)["bit_identical"]  # deterministic
    other = convert_model(tiny_whisper(seed=1), tmp_path / "other")
    assert not compare(out, other)["bit_identical"]
