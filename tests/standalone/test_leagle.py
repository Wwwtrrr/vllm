# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts; run with --confcutdir=tests/standalone without CUDA imports.

Set LEAGLE_TRAINING_ROOT to the looped_eagle checkout for real training parity.
"""

import ast
import copy
import importlib.util
import inspect
import os
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Qwen3Config

from vllm.v1.worker.gpu.spec_decode.speculator_config import get_method_config_class

ROOT = Path(__file__).resolve().parents[2]


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model_module = load_file("leagle_model", "vllm/model_executor/models/qwen3_leagle.py")
context_module = load_file(
    "leagle_context", "vllm/v1/worker/gpu/spec_decode/leagle/context.py"
)
pd_module = load_file("leagle_pd", "vllm/v1/worker/gpu/spec_decode/leagle/pd.py")
algos = load_file(
    "leagle_algos", "vllm/transformers_utils/configs/speculators/algos.py"
)
graph_base = ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
graph_base.CudaGraphManager = type("CudaGraphManager", (), {})
with patch.dict(sys.modules, {graph_base.__name__: graph_base}):
    graph_module = load_file(
        "leagle_graph", "vllm/v1/worker/gpu/spec_decode/leagle/graph.py"
    )
with patch.dict(
    sys.modules,
    {
        graph_base.__name__: graph_base,
        "vllm.v1.worker.gpu.spec_decode.leagle.graph": graph_module,
    },
):
    execution_module = load_file(
        "leagle_execution", "vllm/v1/worker/gpu/spec_decode/leagle/execution.py"
    )


@pytest.fixture(autouse=True)
def seed_cpu():
    torch.manual_seed(42)
    torch.set_num_threads(1)


@pytest.mark.parametrize("steps", [None, 3])
def test_registered_leagle_config_uses_checkpoint_defaults_and_aux_states(steps):
    spec = SimpleNamespace(
        method="leagle",
        custom_method=None,
        target_model_config=None,
        num_speculative_tokens=steps,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                leagle_config={"candidate_head_rank": 320},
                leagle_trained_speculative_tokens=7,
            )
        ),
    )
    config_class = get_method_config_class(spec)
    assert model_module.LEagleDraftModel.speculator_config_class is config_class
    config_class.resolve_num_speculative_tokens(spec)
    config = config_class(spec)
    assert spec.num_speculative_tokens == (7 if steps is None else steps)
    assert config.uses_aux_hidden_states and config.uses_target_hidden_states
    assert config.num_lookahead_tokens == spec.num_speculative_tokens
    with pytest.raises(ValueError, match="requires a LEAGLE checkpoint"):
        config_class.default_model(spec)


def architecture(layers=2, loops=2, reduced=False, norm=True, window=None):
    decoder = Qwen3Config(
        vocab_size=24,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_sliding_window=window is not None,
        sliding_window=window,
        layer_types=["full_attention" if window is None else "sliding_attention"]
        * layers,
    )
    return dict(
        transformer_layer_config=decoder.to_dict(),
        aux_hidden_state_layer_ids=[1, 0],
        num_loops=loops,
        norm_output=norm,
        draft_vocab_size=12 if reduced else 24,
    )


def make_model(config):
    draft = SimpleNamespace(hf_config=SimpleNamespace(leagle_config=config))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=draft)
    )
    return model_module.LEagleDraftModel(vllm_config=config).eval()


@pytest.mark.parametrize("batch,kv_heads,groups", [(1, 1, 2), (4, 8, 4)])
def test_single_token_gqa_shares_kv_and_preserves_head_order(batch, kv_heads, groups):
    query = torch.randn(batch, kv_heads * groups, 1, 8, dtype=torch.float64)
    # A partial static cache can have padding between the context and draft.
    cache = torch.randn(2, batch, kv_heads, 23, 8, dtype=query.dtype)
    key, value = cache[:, :, :, :17]
    positions = torch.arange(17)
    visible = (positions < (12 - torch.arange(batch))[:, None]) | (positions >= 14)
    mask = visible[:, None, None, :]
    sdpa = torch.nn.functional.scaled_dot_product_attention
    expected = sdpa(
        query,
        key.repeat_interleave(groups, dim=1),
        value.repeat_interleave(groups, dim=1),
        attn_mask=mask,
    )
    with patch.object(
        model_module.F, "scaled_dot_product_attention", wraps=sdpa
    ) as call:
        actual = model_module._single_token_gqa(query, key, value, mask)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    _, used_key, used_value = call.call_args.args
    assert used_key is key and used_value is value


def test_config_preserves_training_geometry_and_feature_order():
    config = architecture(3, 4, reduced=True, norm=False, window=8)
    converted = copy.deepcopy(config["transformer_layer_config"])
    algos.update_leagle(config, converted)
    assert converted["leagle_config"] == {**config, "loop_mode": "full"}
    assert converted["eagle_aux_hidden_state_layer_ids"] == [0, 1]
    assert converted["architectures"] == ["LEagleDraftModel"]


@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize(
    "mode,order",
    [
        ("full", [("a0", "f0"), ("a1", "f1")] * 3),
        ("attn", [("a0", "a0", "a0", "f0"), ("a1", "a1", "a1", "f1")]),
        ("ffn", [("a0", "f0", "f0", "f0"), ("a1", "f1", "f1", "f1")]),
    ],
)
def test_public_forward_recurs_with_immutable_logical_depth_caches(norm, mode, order):
    model = make_model({**architecture(2, 3, norm=norm), "loop_mode": mode})
    context = torch.randn(1, 5, 16)
    anchor = torch.tensor([[3]])
    positions = torch.arange(5)[None]
    rope = model.rotary_emb(context, positions)
    context_kvs = [
        layer.self_attn.project_context(context, rope) for layer in model.layers
    ]
    visits = []
    handles = [
        module.register_forward_pre_hook(lambda *_args, name=name: visits.append(name))
        for index, layer in enumerate(model.layers)
        for name, module in ((f"a{index}", layer.self_attn), (f"f{index}", layer.mlp))
    ]
    first = model(
        anchor,
        torch.tensor([[5]]),
        hidden_states=context[:, -1:],
        context_kvs=context_kvs,
        attention_masks={None: None},
    )
    for handle in handles:
        handle.remove()
    assert visits == [visit for layer_order in order for visit in layer_order]
    token = model.compute_logits(first.hidden_states).argmax(-1)
    snapshot = [(key.clone(), value.clone()) for key, value in first.past_draft_kv]
    second = model(
        token,
        torch.tensor([[6]]),
        hidden_states=first.recurrent_state,
        context_kvs=context_kvs,
        attention_masks={None: None},
        past_draft_kv=first.past_draft_kv,
    )
    assert len(second.past_draft_kv) == (2 if mode == "ffn" else 6)
    for before, original, updated in zip(
        snapshot, first.past_draft_kv, second.past_draft_kv
    ):
        for saved, previous, current in zip(before, original, updated):
            torch.testing.assert_close(saved, previous)
            assert previous.shape[-2] == 1 and current.shape[-2] == 2
    expected = torch.cat(
        (token, model.compute_logits(second.hidden_states).argmax(-1)), 1
    )
    calls = []
    handle = model.register_forward_hook(lambda *_args: calls.append(True))
    actual = model.propose_context(context, anchor, 2)
    torch.testing.assert_close(actual, expected)
    assert len(calls) == 2
    calls.clear()
    actual = model.propose_static(context, torch.tensor([5]), anchor, 2)
    handle.remove()
    torch.testing.assert_close(actual, expected)
    assert len(calls) == 2


def test_saved_speculators_config_selects_leagle_without_mutating_checkpoint(
    monkeypatch,
):
    name = "vllm.transformers_utils.configs.speculators.algos"
    monkeypatch.setitem(sys.modules, name, algos)
    utils = ModuleType("vllm.transformers_utils.utils")
    utils.without_trust_remote_code = lambda kwargs: kwargs
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    module = load_file(
        "leagle_speculators_config",
        "vllm/transformers_utils/configs/speculators/base.py",
    )
    source = architecture()
    source.update(
        loop_mode="ffn",
        speculators_model_type="leagle",
        speculators_config={
            "verifier": {"name_or_path": "target"},
            "proposal_methods": [{"speculative_tokens": 15}],
        },
    )
    before = copy.deepcopy(source)
    flattened = module.SpeculatorsConfig.extract_transformers_pre_trained_config(source)
    assert source == before
    speculative = module.SpeculatorsConfig.extract_vllm_speculative_config(source)
    assert speculative == {"method": "leagle", "num_speculative_tokens": 15}
    hf = module.SpeculatorsConfig(**flattened)
    assert hf.leagle_config["num_loops"] == 2
    assert hf.leagle_config["loop_mode"] == "ffn"
    assert hf.leagle_trained_speculative_tokens == 15
    assert hf.eagle_aux_hidden_state_layer_ids == [0, 1]


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_loops", 0),
        ("num_loops", True),
        ("loop_mode", "mlp"),
        ("latent_rollout", True),
        ("latent_feedback", "projection"),
        ("draft_vocab_size", 0),
        ("aux_hidden_state_layer_ids", []),
        ("aux_hidden_state_layer_ids", [1, 1]),
        ("aux_hidden_state_layer_ids", [-1]),
    ],
)
def test_invalid_training_geometry_is_rejected(key, value):
    config = architecture()
    config[key] = value
    with pytest.raises(ValueError):
        algos.update_leagle(config, copy.deepcopy(config["transformer_layer_config"]))


@pytest.mark.parametrize("reduced", [False, True])
def test_checkpoint_loader_requires_all_inference_weights_and_valid_mapping(reduced):
    config = architecture(reduced=reduced)
    original, restored = make_model(config), make_model(config)
    if reduced:
        original.d2t.copy_(torch.arange(12))  # absolute ids = 0, 2, ..., 22
    weights = original.state_dict()
    restored.load_weights(weights.items())
    for name, value in weights.items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    missing = dict(weights)
    del missing["input_fc.weight"]
    with pytest.raises(ValueError, match="Missing"):
        restored.load_weights(missing.items())
    if reduced:
        weights["d2t"] = torch.full((12,), 24)
        with pytest.raises(ValueError, match="mapping"):
            restored.load_weights(weights.items())


def test_context_rollback_chunked_prefill_and_slot_reuse():
    cache = context_module.LEagleContext(2, 16, 4, dtype=torch.float32, device="cpu")
    cache.update(0, "first", 0, torch.ones(3, 4))
    cache.update(0, "first", 3, torch.ones(2, 4) * 2)
    value = cache.update(0, "first", 3, torch.ones(1, 4) * 7)
    assert value.shape == (1, 4, 4)
    assert torch.all(value[:, -1] == 7)
    with pytest.raises(RuntimeError, match="missing target context"):
        cache.update(1, "gap", 2, torch.ones(1, 4))
    value = cache.update(0, "replacement", 0, torch.ones(1, 4) * 9)
    assert value.shape == (1, 1, 4)


@pytest.fixture
def runtime(monkeypatch):
    # Isolate scheduler behavior from CUDA/Triton model-runner initialization.
    dependencies = {
        "vllm.compilation.backends": {"set_model_tag": lambda _: nullcontext()},
        "vllm.model_executor.model_loader": {"get_model": lambda **_: None},
        "vllm.v1.worker.gpu.spec_decode.leagle.context": {
            "LEagleContext": context_module.LEagleContext,
        },
        "vllm.v1.worker.gpu.spec_decode.leagle.graph": vars(graph_module),
        "vllm.v1.worker.gpu.spec_decode.leagle.execution": vars(execution_module),
        "vllm.v1.worker.gpu.spec_decode.speculator": {"DraftModelSpeculator": object},
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return load_file(
        "leagle_runtime", "vllm/v1/worker/gpu/spec_decode/leagle/speculator.py"
    )


def test_proposer_accepts_actual_runner_profile_and_decode_calls(runtime):
    source = ROOT / "vllm/v1/worker/gpu/model_runner.py"
    calls = []
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "self.speculator.propose"
        ):
            calls.append(node)
    assert len(calls) >= 2  # Profiling and real decoding must both bind.
    signature = inspect.signature(runtime.LEagleSpeculator.propose)
    for call in calls:
        signature.bind(
            object(),
            *[object() for _ in call.args],
            **{kw.arg: object() for kw in call.keywords},
        )


@pytest.mark.parametrize("full_draft", [False, True])
def test_proposer_uses_verified_prefix_and_bonus_anchor(runtime, full_draft):
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.model = make_model(architecture())
    proposer.device = torch.device("cpu")
    proposer.num_speculative_steps = 3
    proposer.max_model_len = 32
    proposer.draft_tokens = torch.empty((2, 3), dtype=torch.long)
    proposer.context = context_module.LEagleContext(
        2, 32, 16, dtype=torch.float32, device="cpu"
    )
    proposer.full_draft = full_draft
    if full_draft:
        inputs = graph_module.LEagleGraphInputs.allocate(
            proposer.model, 32, 16, dtype=torch.float32, device="cpu"
        )
        proposer.graph_runner = graph_module.LEagleGraphRunner(
            proposer.model, inputs, 3, CPUReplayBackend()
        )
        proposer.graph_runner.capture()
    anchor = torch.tensor([[3], [7]])
    history = []

    def call(start, length, rejected, sampled=1):
        aux = [torch.randn(length, 16) for _ in range(2)]
        batch = SimpleNamespace(
            num_reqs=1,
            req_ids=["request"],
            idx_mapping_np=np.array([1]),
            positions=torch.arange(start, start + length),
            query_start_loc_np=np.array([0, length]),
        )
        output = proposer.propose(
            batch,
            {},
            {},
            None,
            aux,
            torch.tensor([sampled]),
            torch.tensor([rejected]),
            anchor,
            None,
            None,
            None,
        ).clone()
        history.append(proposer.model.project_context(torch.cat(aux[::-1], -1)))
        return output

    assert (call(0, 3, 0, sampled=0) == -1).all()  # Partial prefill.
    output = call(3, 2, 0)
    context = torch.cat(history, dim=0)[None]
    expected = proposer.model.propose_context(context, anchor[1:], 3)
    torch.testing.assert_close(output, expected)
    output = call(5, 4, 2)  # Two rejected target feature positions are discarded.
    context = torch.cat((context, history[-1][:2][None]), dim=1)
    assert proposer.context.lengths[1] == 7
    torch.testing.assert_close(
        output, proposer.model.propose_context(context, anchor[1:], 3)
    )
    if full_draft:
        assert proposer.graph_runner.proposal_replays == 2
        assert proposer.graph_runner.projection_replays == 3


def _pd_proposer(runtime, model, slot, pages, *, producer, direct=False):
    opts = dict(dtype=model.fc.weight.dtype, device="cpu")
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.model = model
    proposer.context = context_module.LEagleContext(2, 32, 16, **opts)
    proposer.execution = execution_module.LEagleExecution(
        model, proposer.context, 5, 7, execution_module.LEagleExecutionOptions(), **opts
    )
    proposer.num_speculative_steps = 7
    proposer.draft_tokens = torch.empty(2, 7, dtype=torch.long)
    # Simulate a separate hybrid cache group with padding between physical pages.
    width = model.fc.out_features
    if direct:
        width = sum(
            2 * layer.self_attn.num_kv_heads * layer.self_attn.head_dim
            for layer in model.layers
        )
    storage = torch.full((6, 1, 5, width), -1.0, **opts)
    layer = SimpleNamespace(layer_name="context", kv_cache=storage[:, :, :4])
    proposer.pd_context = pd_module.LEaglePDContext(
        layer, is_producer=producer, transfer_draft_kv=direct
    )
    groups = [
        SimpleNamespace(layer_names=["target"], block_size=8),
        SimpleNamespace(layer_names=["context"], block_size=4),
    ]
    table = torch.zeros(2, 3, dtype=torch.int32)
    table[slot] = torch.tensor(pages)
    tables = SimpleNamespace(
        block_tables=[None, SimpleNamespace(gpu=table)],
        num_blocks=SimpleNamespace(np=np.array([[0, 0], [3, 3]])),
        block_sizes=[8, 4],
    )
    proposer.pd_context.bind(SimpleNamespace(kv_cache_groups=groups), tables)
    return proposer, storage


def _pd_request(pages, computed):
    return SimpleNamespace(
        req_id="req",
        num_computed_tokens=computed,
        packed_block_ids=([], pages),
        sampling_params=None,
    )


def _pd_step(proposer, slot, start, features, count):
    size = len(features)
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req"],
        idx_mapping_np=np.array([slot]),
        positions=torch.arange(start, start + size),
        query_start_loc_np=np.array([0, size]),
    )
    return proposer.propose(
        batch,
        {},
        {},
        None,
        [features[:, 16:], features[:, :16]],
        torch.tensor([int(count > 0)]),
        torch.tensor([0]),
        torch.tensor([[3], [7]]),
        None,
        None,
        None,
        num_speculative_tokens=count,
    )


@pytest.mark.parametrize("producer_tokens", [10, 11])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("direct", [False, True])
@torch.inference_mode()
def test_pd_chunked_prefill_matches_local_draft_after_page_remap(
    runtime, producer_tokens, replay, direct, monkeypatch
):
    if direct and replay:
        # Force separate gathers of each page, including a partial final page.
        monkeypatch.setattr(pd_module, "_RESTORE_CHUNK_BYTES", 1)
    model = make_model(architecture()).bfloat16()
    model.configure_inference(fused_projections=True)
    src, dst = [4, 2, 5], [3, 1, 2]
    producer, sent = _pd_proposer(runtime, model, 0, src, producer=True, direct=direct)
    consumer, received = _pd_proposer(
        runtime, model, 1, dst, producer=False, direct=direct
    )
    if replay:
        for proposer in (producer, consumer):
            proposer.full_draft = True
            proposer.graph_runner = execution_module.LEagleOptimizedGraphRunner(
                proposer.execution, TreeCPUReplayBackend()
            )
            proposer.graph_runner.capture()
    # Reuse the same request ID and slots with a different prefix.
    for _ in range(2):
        features = torch.randn(11, 32, dtype=torch.bfloat16)
        producer.add_request(0, _pd_request(src, 0))
        for start in range(0, producer_tokens, 5):
            chunk = features[start : min(start + 5, producer_tokens)]
            assert (_pd_step(producer, 0, start, chunk, 0) == -1).all()
        assert (sent[:, :, 4] == -1).all()
        assert (sent[0] == -1).all()
        received[dst] = sent[src]
        # Decode always recomputes the last token, even if P sent its page.
        consumer.add_request(1, _pd_request(dst, 10))
        consumer.context.values[1].fill_(float("nan"))
        actual = _pd_step(consumer, 1, 10, features[10:], 7)
        prefix = model.project_context(features[None])
        expected = model.propose_context(prefix, torch.tensor([[7]]), 7)
        torch.testing.assert_close(actual, expected)
        if direct:
            assert consumer.context.values[1, :10].isnan().all()
            torch.testing.assert_close(consumer.context.values[1, 10], prefix[0, 10])
        else:
            torch.testing.assert_close(consumer.context.values[1, :11], prefix[0])
        kv = model.prepare_context_kv(prefix, torch.arange(11)[None])
        for cached, pair in zip(consumer.execution.prefix_kv, kv, strict=True):
            for tensor, value in zip(cached, pair, strict=True):
                torch.testing.assert_close(tensor[1, :, :11], value[0])
        # The next step must use the local prefix, with no second remote read.
        received.fill_(float("nan"))
        step = torch.randn(1, 32, dtype=torch.bfloat16)
        actual = _pd_step(consumer, 1, 11, step, 7)
        prefix = model.project_context(torch.cat([features, step])[None])
        expected = model.propose_context(prefix, torch.tensor([[7]]), 7)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("direct", [False, True])
@torch.inference_mode()
def test_pd_two_tp_ranks_restore_mixed_slots_without_collectives(runtime, direct):
    config = architecture(layers=2, loops=1)
    dense = make_model(config).bfloat16()
    cfg = runtime_config()
    cfg.parallel_config.tensor_parallel_size = 2
    cfg.speculative_config.draft_model_config.hf_config.leagle_config = config
    hub = ThreadTPCollectives(2)
    # A longer remote prefix enters at row 0 (slot 1), followed by slot 0.
    features = torch.randn(9, 32, dtype=torch.bfloat16)
    hidden = dense.project_context(features)
    for rank in range(2):
        shard = (
            model_module.LEagleDraftModel(vllm_config=cfg, tp_group=hub.group(rank))
            .eval()
            .bfloat16()
        )
        shard.load_weights(dense.state_dict().items())
        producer, sent = _pd_proposer(
            runtime, shard, 1, [4, 2, 3], producer=True, direct=direct
        )
        producer.pd_context.tables.block_tables[1].gpu[0, 0] = 5
        producer.execution.project(features[:4], torch.arange(4))
        producer.pd_context.publish([(1, "a", 0, 0, 4)], producer.execution)
        producer.execution.project(features[4:], torch.tensor([4, 5, 0, 1, 2]))
        producer.pd_context.publish(
            [(1, "a", 4, 0, 2), (0, "b", 0, 2, 5)], producer.execution
        )
        consumer, received = _pd_proposer(
            runtime, shard, 1, [3, 5, 2], producer=False, direct=direct
        )
        consumer.pd_context.tables.block_tables[1].gpu[0, 0] = 1
        received[[3, 5, 1]] = sent[[4, 2, 5]]
        for slot, req_id, blocks, length in ((0, "b", [1], 3), (1, "a", [3, 5], 6)):
            request = _pd_request(blocks, length)
            request.req_id = req_id
            consumer.add_request(slot, request)
        # D has already projected the new suffix before restoring the prefix.
        consumer.execution.project(features[:2], torch.tensor([6, 3]))
        live = [t[:, :, :2] for pair in consumer.execution.new_kv for t in pair]
        suffix = [t.clone() for t in live]
        rotations = []
        with shard.rotary_emb.register_forward_pre_hook(
            lambda _, args, lengths=rotations: lengths.append(args[0].size(1))
        ):
            consumer.pd_context.restore(
                [(1, "a", 6, 0, 1), (0, "b", 3, 1, 2)], consumer.execution
            )
        assert sum(rotations) == (0 if direct else 9)
        torch.testing.assert_close(live, suffix, rtol=0, atol=0)
        assert consumer.context.lengths == [3, 6]
        for slot, prefix in ((1, hidden[:6]), (0, hidden[6:])):
            expected = dense.prepare_context_kv(
                prefix[None], torch.arange(len(prefix))[None]
            )
            for pair, ref in zip(consumer.execution.prefix_kv, expected, strict=True):
                for local, full in zip(pair, ref, strict=True):
                    torch.testing.assert_close(
                        local[slot, :, : len(prefix)], full[0, rank : rank + 1]
                    )


def test_pd_rejects_missing_pages_and_wrong_decode_position(runtime):
    pages = [3, 1, 2]
    consumer, _ = _pd_proposer(
        runtime, make_model(architecture()), 1, pages, producer=False
    )
    with pytest.raises(RuntimeError, match="missing transferred prefix blocks"):
        consumer.add_request(1, _pd_request(pages[:2], 10))
    consumer.add_request(1, _pd_request(pages, 10))
    with pytest.raises(RuntimeError, match="first decode position"):
        _pd_step(consumer, 1, 9, torch.randn(1, 32), 7)
    assert consumer.context.lengths[1] == 0


def test_pd_rejects_virtual_prefill_and_skips_null_warmup_pages(runtime):
    pages = [3, 1, 2]
    model = make_model(architecture())
    consumer, _ = _pd_proposer(runtime, model, 1, pages, producer=False)
    request = _pd_request(pages, 10)
    request.sampling_params = SimpleNamespace(
        extra_args={"kv_transfer_params": {"do_virtual": True}}
    )
    with pytest.raises(RuntimeError, match="real prefix transfer"):
        consumer.add_request(1, request)
    producer, sent = _pd_proposer(runtime, model, 0, pages, producer=True)
    producer.pd_context.tables.redirect_writes_to_null_block = True
    producer.add_request(0, _pd_request([0], 0))
    _pd_step(producer, 0, 0, torch.randn(3, 32), 0)
    assert (sent == -1).all()


@pytest.fixture
def pd_config(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.config", SimpleNamespace(set_current_vllm_config=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.extract_hidden_states",
        SimpleNamespace(
            CacheOnlyAttentionLayer=lambda prefix, **kw: SimpleNamespace(
                layer_name=prefix, **kw
            )
        ),
    )
    cfg = runtime_config()
    cfg.model_config.hf_text_config = cfg.model_config.hf_config
    cfg.kv_transfer_config = SimpleNamespace(
        is_kv_producer=True, kv_connector_extra_config={}
    )
    return cfg


@pytest.mark.parametrize("direct", [False, True])
def test_pd_registration_matches_projection_across_peers(pd_config, direct):
    cfg = pd_config
    if not direct:
        extra = cfg.kv_transfer_config.kv_connector_extra_config
        extra["leagle_transfer_draft_kv"] = False
    model = make_model(architecture()).bfloat16()
    producer = pd_module.LEaglePDContext.register(cfg, model)
    assert producer.is_producer and producer.layer.is_draft_layer
    assert producer.layer.num_heads == 1
    assert producer.layer.head_size == (32 if direct else 16)
    assert producer.layer.tp_replicated == (not direct)
    cfg.kv_transfer_config.is_kv_producer = False
    consumer = pd_module.LEaglePDContext.register(cfg, model)
    assert not consumer.is_producer
    assert consumer.layer.layer_name == producer.layer.layer_name
    with torch.no_grad():
        model.layers[1].self_attn.k_proj.weight[0, 0] += 1
    modified = pd_module.LEaglePDContext.register(cfg, model)
    assert (modified.layer.layer_name != producer.layer.layer_name) == direct
    with torch.no_grad():
        model.fc.weight[0, 0] += 1
    other = pd_module.LEaglePDContext.register(cfg, model)
    assert other.layer.layer_name != producer.layer.layer_name


@torch.inference_mode()
def test_pd_signature_matches_all_ranks_and_covers_remote_shards(pd_config):
    cfg = pd_config
    cfg.parallel_config.tensor_parallel_size = 2
    hub = ThreadTPCollectives(2)
    dense = make_model(architecture()).bfloat16()
    shards = [
        model_module.LEagleDraftModel(vllm_config=cfg, tp_group=hub.group(rank))
        .eval()
        .bfloat16()
        for rank in range(2)
    ]
    for shard in shards:
        shard.load_weights(dense.state_dict().items())

    def register(rank):
        return pd_module.LEaglePDContext.register(cfg, shards[rank]).layer.layer_name

    first, second = hub.run(register)
    assert first == second
    shards[1].layers[0].self_attn.v_proj.weight[0, 0] += 1
    changed, peer = hub.run(register)
    assert changed == peer and changed != first


def runtime_config():
    trained = architecture()
    hf = SimpleNamespace(leagle_config=trained)
    target = Qwen3Config(**trained["transformer_layer_config"])
    target.num_hidden_layers = 4
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, hf_config=target),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
            draft_sample_method="greedy",
            parallel_drafting=False,
            enable_adaptive_verification=False,
            use_local_argmax_reduction=False,
            draft_model_config=SimpleNamespace(hf_config=hf, quantization=None),
        ),
    )


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("model_config.enforce_eager", False, "FULL"),
        ("cache_config.enable_prefix_caching", True, "prefix-caching"),
        ("parallel_config.pipeline_parallel_size", 2, "PP=DCP"),
        ("parallel_config.decode_context_parallel_size", 2, "PP=DCP"),
        ("parallel_config.prefill_context_parallel_size", 2, "PP=DCP"),
        (
            "speculative_config.draft_parallel_config.tensor_parallel_size",
            2,
            "draft TP",
        ),
        ("speculative_config.draft_sample_method", "probabilistic", "greedy"),
        ("speculative_config.parallel_drafting", True, "parallel drafting"),
        ("speculative_config.draft_model_config.quantization", "fp8", "quantization"),
        ("model_config.hf_config.hidden_size", 32, "hidden sizes"),
        ("model_config.hf_config.vocab_size", 32, "vocabularies"),
        ("kv_transfer_config", object(), "remote KV"),
        ("lora_config", object(), "LoRA"),
    ],
)
def test_unsupported_runtime_fails_explicitly(runtime, path, value, message):
    config = runtime_config()
    runtime.validate_leagle_runtime(config)
    parent = config
    *parts, name = path.split(".")
    for part in parts:
        parent = getattr(parent, part)
    setattr(parent, name, value)
    with pytest.raises(ValueError, match=message):
        runtime.validate_leagle_runtime(config)


@pytest.mark.parametrize(
    "case", ["eager", "decode_full", "4b_weights", "multimodal", "mixed_full"]
)
def test_qwen36_moe_checks_text_config_and_decode_graph_mode(runtime, case):
    config = runtime_config()
    model = config.model_config
    model.hf_text_config = model.hf_config
    model.hf_config = SimpleNamespace(model_type="qwen3_5_moe")
    model.architecture = "Qwen3_5MoeForConditionalGeneration"
    model.multimodal_config = SimpleNamespace(language_model_only=True)
    if case in ("decode_full", "mixed_full"):
        model.enforce_eager = False
        config.compilation_config = SimpleNamespace(
            cudagraph_mode=SimpleNamespace(
                name="FULL_DECODE_ONLY" if case == "decode_full" else "FULL",
                has_full_cudagraphs=lambda: True,
            )
        )
    if case in ("eager", "decode_full"):
        runtime.validate_leagle_runtime(config)
        return
    if case == "4b_weights":
        model.hf_text_config.hidden_size *= 2
        message = "hidden sizes"
    elif case == "multimodal":
        model.multimodal_config.language_model_only = False
        message = "language_model_only"
    else:
        message = "requires cudagraph_mode=FULL_DECODE_ONLY"
    with pytest.raises(ValueError, match=message):
        runtime.validate_leagle_runtime(config)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_full_target_and_draft_configuration_is_accepted(runtime, tp):
    config = runtime_config()
    config.parallel_config.tensor_parallel_size = tp
    config.speculative_config.draft_parallel_config.tensor_parallel_size = tp
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
    )
    runtime.validate_leagle_runtime(config)
    config.parallel_config.use_sequence_parallel_moe = True
    with pytest.raises(ValueError, match="sequence parallel"):
        runtime.validate_leagle_runtime(config)
    config.parallel_config.use_sequence_parallel_moe = False
    config.compilation_config.cudagraph_mode.has_full_cudagraphs = lambda: False
    with pytest.raises(ValueError, match="FULL"):
        runtime.validate_leagle_runtime(config)


class CPUReplayBackend:
    """Exercise buffer/replay orchestration; this is not a hardware graph."""

    def __init__(self):
        self.captures = 0

    def capture(self, forward):
        self.captures += 1
        output = forward().clone()
        return SimpleNamespace(replay=lambda: output.copy_(forward())), output


class TreeCPUReplayBackend(CPUReplayBackend):
    def capture(self, forward):
        from torch.utils._pytree import tree_map

        self.captures += 1
        output = tree_map(lambda tensor: tensor.clone(), forward())
        return SimpleNamespace(
            replay=lambda: tree_map(
                lambda target, value: target.copy_(value), output, forward()
            )
        ), output


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("native_hooks", [False, True])
def test_packed_projections_preserve_logits_and_checkpoint_names(dtype, native_hooks):
    reference = make_model(architecture(2, 2, window=4)).to(dtype=dtype)
    optimized = copy.deepcopy(reference)
    keys = set(optimized.state_dict())
    add_calls, swiglu_calls = [], []

    def add_rmsnorm(hidden, update, weight, epsilon):
        add_calls.append(hidden.shape)
        summed = hidden + update
        normalized = summed.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(-1, keepdim=True) + epsilon
        )
        return summed, normalized.to(weight.dtype) * weight

    def swiglu(packed):
        swiglu_calls.append(packed.shape)
        gate, up = packed.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    optimized.configure_inference(
        fused_projections=True,
        add_rms_norm=add_rmsnorm if native_hooks else None,
        swiglu=swiglu if native_hooks else None,
    )
    assert set(optimized.state_dict()) == keys
    context = torch.randn(1, 7, 16, dtype=dtype)
    anchor = torch.tensor([[3]])
    expected_logits, actual_logits = [], []
    reference.lm_head.register_forward_hook(
        lambda _m, _a, value: expected_logits.append(value)
    )
    optimized.lm_head.register_forward_hook(
        lambda _m, _a, value: actual_logits.append(value)
    )
    expected = reference.propose_context(context, anchor, 3)
    actual = optimized.propose_context(context, anchor, 3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.cat(actual_logits, 1), torch.cat(expected_logits, 1)
    )
    assert len(add_calls) == len(swiglu_calls) == (12 if native_hooks else 0)
    with torch.no_grad():
        reference.layers[0].self_attn.q_proj.weight.add_(0.1)
    optimized.load_weights(reference.state_dict().items())
    assert optimized.layers[0].swiglu is (swiglu if native_hooks else None)
    torch.testing.assert_close(
        optimized.layers[0].self_attn._qkv_weight[:16],
        reference.layers[0].self_attn.q_proj.weight,
    )


@torch.inference_mode()
@pytest.mark.parametrize("use_hook", [True, False])
@pytest.mark.parametrize("steps", [1, 7, 15])
def test_cached_full_attention_mask_and_rotation_hook(steps, use_hook):
    model = make_model(architecture(1, 1)).to(torch.bfloat16)
    model.configure_inference(fused_projections=True, grouped_decode=True)
    state = torch.randn(3, 9, 16, dtype=torch.bfloat16)
    anchor = torch.tensor([[4], [6], [8]])
    lengths = torch.tensor([9, 4, 1])
    kv = model.prepare_context_kv(state, torch.arange(9)[None].expand(3, -1))
    reference = model.propose_static(state, lengths, anchor, steps)
    attn = model.layers[0].self_attn
    masks, strides = [], []

    def rotate(q, k, cos, sin):
        strides.append((cos.stride(0), sin.stride(0)))
        if not use_hook:
            return None
        return model_module._rope(q, cos, sin), model_module._rope(k, cos, sin)

    def collect(_module, args):
        masks.append(args[4])

    attn.qk_rope_impl = rotate
    handle = attn.register_forward_pre_hook(collect)
    try:
        actual = model.propose_cached(
            state[torch.arange(3), lengths - 1, None], kv, lengths, anchor, steps
        )
    finally:
        handle.remove()
    assert torch.equal(actual, reference)
    assert len(strides) == steps
    assert len({t.untyped_storage().data_ptr() for t in masks}) == 1
    for i, mask in enumerate(masks):
        assert mask.shape == (3, 1, 1, 9 + i + 1)
        assert torch.equal(mask[:, 0, 0, :9], torch.arange(9) < lengths[:, None])
        assert mask[..., 9:].all()


@torch.inference_mode()
@pytest.mark.parametrize(
    "mode,visits", [("full", [2, 1, 2, 1]), ("attn", [2, 2, 1, 1]), ("ffn", [2, 1])]
)
def test_static_workspace_follows_layer_and_loop_order(mode, visits):
    config = architecture(2, 2)
    config["loop_mode"] = mode
    model = make_model(config)
    # Use real attention modules with distinct local KV counts.
    other = copy.deepcopy(config)
    other["transformer_layer_config"]["num_key_value_heads"] = 1
    model.layers[1].self_attn = make_model(other).layers[1].self_attn
    model.configure_inference(fused_projections=True, grouped_decode=True)
    contexts = torch.randn(3, 13, 16)
    lengths = torch.tensor([5, 13, 9])
    anchors = torch.tensor([[1], [2], [3]])
    workspace = model.allocate_static_kv(
        4, 17, 7, dtype=contexts.dtype, device=contexts.device
    ).view(3, 13, 7)
    assert [k.size(1) for k, _ in workspace.draft] == visits
    assert [k.size(1) for k, _ in workspace.attention] == [2, 1]
    assert len({t.data_ptr() for pair in workspace.draft for t in pair}) == 2 * len(
        visits
    )
    projected = model.prepare_context_kv(contexts, torch.arange(13)[None].expand(3, -1))
    expected = model.propose_static(contexts, lengths, anchors, 7)
    actual = model.propose_cached(
        contexts[torch.arange(3), lengths - 1, None],
        projected,
        lengths,
        anchors,
        7,
        workspace,
    )
    assert torch.equal(actual, expected)


@torch.inference_mode()
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("loops", [1, 2])
def test_cached_rollout_batches_rope_and_trims_only_sliding_layers(static, loops):
    config = architecture(2, loops, norm=False, window=4)
    config["transformer_layer_config"]["layer_types"][1] = "full_attention"
    model = make_model(config)
    context = torch.randn(2, 11, 16)
    lengths = torch.tensor([2, 9])
    anchors = torch.tensor([[1], [3]])
    positions = torch.arange(11)[None].expand(2, -1)
    kv = model.prepare_context_kv(context, positions)
    expected = model.propose_static(context, lengths, anchors, 5)
    state = context[torch.arange(2), lengths - 1, None]
    workspace = (
        model.allocate_static_kv(2, 11, 5, dtype=context.dtype, device=context.device)
        if static
        else None
    )
    rope_calls, sliding_sizes, full_sizes = [], [], []
    model.rotary_emb.register_forward_pre_hook(
        lambda _, args: rope_calls.append(args[1].clone())
    )
    model.layers[0].self_attn.register_forward_pre_hook(
        lambda _, args: sliding_sizes.append(args[1][0].size(-2))
    )
    model.layers[1].self_attn.register_forward_pre_hook(
        lambda _, args: full_sizes.append(args[1][0].size(-2))
    )
    actual = model.propose_cached(state, kv, lengths, anchors, 5, workspace)
    torch.testing.assert_close(actual, expected)
    assert len(rope_calls) == 1
    torch.testing.assert_close(rope_calls[0], lengths[:, None] + torch.arange(5))
    assert sliding_sizes == [4] * (5 * loops)
    assert full_sizes == [11] * (5 * loops)


@pytest.mark.parametrize(
    "full,grouped_decode,fast_dispatch",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
@pytest.mark.parametrize(
    "reuse,static,batch",
    [
        (True, True, True),
        (False, True, True),
        (True, False, True),
        (True, True, False),
        (False, False, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "candidate",
    [
        False,
        True,
    ],
)
def test_optimized_serving_matches_reference_across_requests_and_rounds(
    runtime, full, grouped_decode, fast_dispatch, reuse, static, batch, dtype, candidate
):
    config = architecture(2, 2, window=4)
    if candidate is True:
        config.update(
            candidate_head=True, candidate_head_rank=4, candidate_head_top_k=3
        )
    reference = make_model(config).to(dtype=dtype)
    model = copy.deepcopy(reference)
    model.configure_inference(fused_projections=True, grouped_decode=grouped_decode)
    context = context_module.LEagleContext(3, 16, 16, dtype=dtype, device="cpu")
    options = execution_module.LEagleExecutionOptions(
        reuse_context_kv=reuse, static_draft_kv=static, batch_drafts=batch
    )
    execution = execution_module.LEagleExecution(
        model, context, 16, 3, options, dtype=dtype, device="cpu"
    )
    execution.fast_dispatch = fast_dispatch
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.model, proposer.context, proposer.execution = model, context, execution
    proposer.full_draft = full
    proposer.num_speculative_steps = 3
    proposer.draft_tokens = torch.empty(3, 3, dtype=torch.long)
    proposer.graph_runner = None
    if full:
        proposer.graph_runner = execution_module.LEagleOptimizedGraphRunner(
            execution, TreeCPUReplayBackend()
        )
        proposer.graph_runner.capture()
    histories = {}
    projected_sizes = []
    prepare_context_kv = model.prepare_context_kv

    def record_projection(context_values, position_values):
        projected_sizes.append(context_values.shape[1])
        return prepare_context_kv(context_values, position_values)

    model.prepare_context_kv = record_projection
    anchors = torch.tensor([[5], [7], [3]])

    def run(rows):
        aux, positions, boundaries = [], [], [0]
        for slot, request_id, start, count, rejected, _sampled in rows:
            features = torch.randn(count, 32, dtype=dtype)
            aux.append(features)
            positions.extend(range(start, start + count))
            boundaries.append(boundaries[-1] + count)
            kept = count - rejected
            if start == 0 or slot not in histories or histories[slot][0] != request_id:
                histories[slot] = (request_id, features[:kept].clone())
            else:
                histories[slot] = (
                    request_id,
                    torch.cat((histories[slot][1][:start], features[:kept])),
                )
        features = torch.cat(aux)
        # Capture order is sorted [0,1]; checkpoint feature order is [1,0].
        batch_input = SimpleNamespace(
            num_reqs=len(rows),
            req_ids=[row[1] for row in rows],
            idx_mapping_np=np.array([row[0] for row in rows]),
            positions=torch.tensor(positions),
            query_start_loc_np=np.array(boundaries),
        )
        output = proposer.propose(
            batch_input,
            {},
            {},
            None,
            [features[:, 16:], features[:, :16]],
            torch.tensor([row[5] for row in rows]),
            torch.tensor([row[4] for row in rows]),
            anchors,
            None,
            None,
            None,
        ).clone()
        for index, (slot, _request_id, _start, _count, _rejected, sampled) in enumerate(
            rows
        ):
            prefix = reference.project_context(histories[slot][1][None])
            if sampled:
                expected = reference.propose_context(
                    prefix, anchors[slot : slot + 1], 3
                )
                torch.testing.assert_close(output[index : index + 1], expected)
            else:
                assert (output[index] == -1).all()
            if reuse:
                position = torch.arange(prefix.shape[1])[None]
                kv = reference.prepare_context_kv(prefix, position)
                for cached, expected_pair in zip(execution.prefix_kv, kv):
                    for tensor, expected_value in zip(cached, expected_pair):
                        torch.testing.assert_close(
                            tensor[slot : slot + 1, :, : prefix.shape[1]],
                            expected_value,
                        )

    run([(2, "a", 0, 4, 0, 1), (0, "b", 0, 2, 0, 0), (1, "c", 0, 3, 0, 1)])
    run([(1, "c", 3, 4, 2, 1), (2, "a", 4, 4, 1, 1), (0, "b", 2, 2, 0, 1)])
    run([(1, "replacement", 0, 1, 0, 1)])
    # Rewind a suffix; neither accepted nor rejected synthetic draft KV is reused.
    run([(2, "a", 5, 2, 1, 1), (0, "b", 4, 3, 0, 1)])
    if full:
        assert proposer.graph_runner.proposal_replays == (4 if batch else 8)
        assert proposer.graph_runner.update_replays == 4
    if reuse:
        # Exactly one projection of the new batch per round, never a projection
        # of complete request prefixes from inside the autoregressive rollout.
        assert len(projected_sizes) == 4


@pytest.mark.parametrize("heads,loops,window", [(1, 1, None), (2, 2, None), (1, 1, 16)])
@pytest.mark.parametrize("replay", [False, True])
@torch.inference_mode()
def test_single_slot_prefix_across_bucket_changes(heads, loops, window, replay):
    config = architecture(1, loops, window=window)
    config["transformer_layer_config"]["num_key_value_heads"] = heads
    opts = dict(dtype=torch.bfloat16, device="cpu")
    model = make_model(config).to(**opts)
    model.configure_inference(fused_projections=True, grouped_decode=True)

    def make_state(share):
        return execution_module.LEagleExecution(
            model,
            context_module.LEagleContext(1, 144, 16, **opts),
            128,
            7,
            execution_module.LEagleExecutionOptions(
                share_prefix_kv=share, extra_context_buckets=[141]
            ),
            **opts,
        )

    baseline, state = make_state(False), make_state(True)
    assert state.prepare_flat_kv_update(
        lambda target, rows, values: target.index_copy_(0, rows.flatten(), values)
    )
    for prefix, work in zip(state.prefix_kv[0], state.workspace.attention[0]):
        assert (prefix.data_ptr() == work.data_ptr()) == (window is None)
    manager = None
    if replay:
        manager = execution_module.LEagleOptimizedGraphRunner(
            state, TreeCPUReplayBackend()
        )
        manager.capture()

    # Grow past the 128 bucket, rewind across it, refill and reuse the slot.
    for start, n in [(0, 128), (128, 9), (123, 3), (126, 8), (134, 10), (0, 5)]:
        features = torch.randn(n, 32, **opts)
        positions = torch.arange(start, start + n)
        outputs = []
        for engine, graphs in ((baseline, None), (state, manager)):
            engine.project(features, positions, graphs)
            engine.update(0, "request", start, 0, n, graphs)
            outputs.append(
                engine.propose(
                    [(0, 0)],
                    torch.tensor([[3]]),
                    torch.zeros(1, 7, dtype=torch.long),
                    7,
                    graphs,
                )
            )
        assert torch.equal(*outputs)
        if replay and start + n == 144:
            manager = execution_module.LEagleOptimizedGraphRunner(
                state, TreeCPUReplayBackend()
            )
            manager.capture()
        for old, new in zip(baseline.prefix_kv[0], state.prefix_kv[0]):
            assert torch.equal(old[:, :, : start + n], new[:, :, : start + n])


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("heads,loops", [(1, 1), (2, 2)])
@torch.inference_mode()
def test_multi_slot_prefix_replay_and_partial_batches(replay, heads, loops):
    config = architecture(1, loops)
    config["transformer_layer_config"]["num_key_value_heads"] = heads
    opts = dict(dtype=torch.bfloat16, device="cpu")
    model = make_model(config).to(**opts)
    model.configure_inference(fused_projections=True, grouped_decode=True)

    def make_state(share):
        return execution_module.LEagleExecution(
            model,
            context_module.LEagleContext(6, 144, 16, **opts),
            144,
            7,
            execution_module.LEagleExecutionOptions(
                share_prefix_kv=share, extra_context_buckets=[141]
            ),
            **opts,
        )

    baseline, state = make_state(False), make_state(True)
    assert state.share_prefix_kv
    assert state.batch_buckets == (1, 2, 4, 5, 6)
    state.fast_dispatch = replay
    assert state.prepare_flat_kv_update(
        lambda target, rows, values: target.index_copy_(0, rows.flatten(), values)
    )
    manager = None
    if replay:
        manager = execution_module.LEagleOptimizedGraphRunner(
            state, TreeCPUReplayBackend()
        )
        manager.capture()

    def update(slot, start, size):
        features = torch.randn(size, 32, **opts)
        for engine, graphs in ((baseline, None), (state, manager)):
            engine.project(features, torch.arange(start, start + size), graphs)
            engine.update(slot, f"req-{slot}", start, 0, size, graphs)

    def compare(active, count=7):
        anchors = torch.tensor([[1], [3], [8], [9], [6], [2]])
        results = [
            engine.propose(active, anchors, torch.full((6, 7), -1), count, graphs)
            for engine, graphs in ((baseline, None), (state, manager))
        ]
        assert torch.equal(*results)
        for slot, length in enumerate(state.context.lengths):
            for old, new in zip(baseline.prefix_kv[0], state.prefix_kv[0]):
                assert torch.equal(old[slot, :, :length], new[slot, :, :length])

    for slot, size in enumerate((144, 16, 27, 15, 10, 8)):
        update(slot, 0, size)
    compare(list(enumerate([5, 3, 2, 1, 0, 4])))
    # Slot zero holds a longer live request and cannot be used for padding.
    compare(list(enumerate([4, 5, 3, 1, 2])))
    compare([(0, 5), (2, 1), (4, 3)], count=4)
    compare([(2, 4)])
    if replay:
        manager = execution_module.LEagleOptimizedGraphRunner(
            state, TreeCPUReplayBackend()
        )
        manager.capture()
    compare(list(enumerate(range(6))))
    update(0, 123, 4)
    compare(list(enumerate(reversed(range(6)))))
    update(0, 127, 11)
    compare([(1, 0), (3, 4)])
    update(4, 0, 3)
    compare(list(enumerate([1, 2, 4, 5, 3, 0])))


@pytest.mark.parametrize("slots,active", [(1, [0]), (4, [3, 1, 2, 0]), (4, [3, 1])])
@torch.inference_mode()
def test_shared_prefix_rollout_avoids_large_kv_transfers(slots, active):
    from torch.utils._python_dispatch import TorchDispatchMode

    class PrefixTransfers(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.operations = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            transfers = (
                torch.ops.aten.index_select.default,
                torch.ops.aten.index_select.out,
                torch.ops.aten.copy_.default,
            )
            if func in transfers and args[0].ndim == 4 and args[0].size(2) >= 128:
                if func == torch.ops.aten.index_select.out:
                    assert kwargs["out"].is_contiguous()
                self.operations.append(func)
            return func(*args, **(kwargs or {}))

    opts = dict(dtype=torch.bfloat16, device="cpu")
    model = make_model(architecture(1, 1)).to(**opts)
    model.configure_inference(grouped_decode=True)
    for share in (False, True):
        engine = execution_module.LEagleExecution(
            model,
            context_module.LEagleContext(slots, 256, 16, **opts),
            8,
            3,
            execution_module.LEagleExecutionOptions(share_prefix_kv=share),
            **opts,
        )
        engine.project(torch.randn(8, 32, **opts), torch.arange(8))
        for slot in range(slots):
            engine.update(slot, f"r-{slot}", 0, 0, 8)
        with PrefixTransfers() as trace:
            engine.propose(
                list(enumerate(active)),
                torch.full((slots, 1), 3),
                torch.zeros(slots, 3, dtype=torch.long),
                3,
            )
        if not share:
            assert len(trace.operations) == 4
        elif len(active) == slots:
            assert not trace.operations
        else:
            assert trace.operations == [torch.ops.aten.index_select.out] * 2


@pytest.mark.parametrize(
    "window,options",
    [
        (None, {"batch_drafts": False}),
        (None, {"reuse_context_kv": False}),
        (None, {"static_draft_kv": False}),
        (4, {}),
    ],
)
@torch.inference_mode()
def test_extra_context_buckets_keep_multi_slot_selection(window, options):
    opts = dict(dtype=torch.float32, device="cpu")
    model = make_model(architecture(1, 1, window=window))
    state = execution_module.LEagleExecution(
        model,
        context_module.LEagleContext(2, 512, 16, **opts),
        16,
        3,
        execution_module.LEagleExecutionOptions(
            **options,
            share_prefix_kv=True,
            extra_context_buckets=[384, 160, 160, 512, 1024],
        ),
        **opts,
    )
    assert state.context_buckets == (128, 160, 256, 384, 512)
    assert not state.share_prefix_kv and not state.direct_prefix
    assert not state.partial_attention
    features = torch.randn(9, 32)
    state.project(features, torch.arange(9))
    state.update(1, "second", 0, 0, 9)
    anchors = torch.tensor([[5], [3]])
    expected = model.propose_context(state.context.values[1:2, :9], anchors[1:], 3)
    actual = state.propose([(0, 1)], anchors, torch.zeros(1, 3, dtype=torch.long), 3)
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_cache_graph_padding_and_recapture_preserve_live_requests():
    model = make_model(architecture(2, 2, window=4))
    context = context_module.LEagleContext(3, 16, 16, dtype=torch.float32, device="cpu")
    execution = execution_module.LEagleExecution(
        model,
        context,
        16,
        3,
        execution_module.LEagleExecutionOptions(),
        dtype=torch.float32,
        device="cpu",
    )
    context.values.fill_(13)
    for pair in execution.prefix_kv:
        for tensor in pair:
            tensor.fill_(17)
    manager = execution_module.LEagleOptimizedGraphRunner(
        execution, TreeCPUReplayBackend()
    )
    manager.capture()
    assert (context.values == 13).all()
    assert all((tensor == 17).all() for pair in execution.prefix_kv for tensor in pair)
    features = torch.randn(16, 32)
    # The 9 valid source tokens occupy the end of the buffer; padding must not
    # read beyond that buffer or write to another live request.
    execution.project(features, torch.arange(16), manager)
    expected_features = execution.projected[7:16].clone()
    expected_kv = tuple(
        tuple(t[:, :, 7:16].clone() for t in pair) for pair in execution.new_kv
    )
    execution.update(2, "request", 0, 7, 16, manager)
    torch.testing.assert_close(context.values[2, :9], expected_features)
    assert (context.values[:2] == 13).all()
    assert (context.values[2, 9:] == 13).all()
    for cached, expected in zip(execution.prefix_kv, expected_kv):
        for storage, value in zip(cached, expected):
            torch.testing.assert_close(storage[2:3, :, :9], value)
            assert (storage[:2] == 17).all()
            assert (storage[2, :, 9:] == 17).all()
    snapshot = context.values.clone()
    kv_snapshot = tuple(tuple(t.clone() for t in pair) for pair in execution.prefix_kv)
    manager = execution_module.LEagleOptimizedGraphRunner(
        execution, TreeCPUReplayBackend()
    )
    manager.capture()
    torch.testing.assert_close(context.values, snapshot)
    for cached, expected in zip(execution.prefix_kv, kv_snapshot):
        for storage, value in zip(cached, expected):
            torch.testing.assert_close(storage, value)


@pytest.mark.parametrize("loops,window,reduced", [(1, None, False), (3, 4, True)])
def test_static_rollout_matches_eager_for_different_lengths_and_stale_padding(
    loops, window, reduced
):
    model = make_model(architecture(2, loops, reduced=reduced, window=window))
    if reduced:
        model.d2t.copy_(torch.arange(12))
    context = torch.randn(3, 16, 16)
    lengths = torch.tensor([9, 3, 1])
    anchor = torch.tensor([[2], [5], [7]])
    expected = torch.cat(
        [
            model.propose_context(
                context[row : row + 1, :length], anchor[row : row + 1], 7
            )
            for row, length in enumerate(lengths.tolist())
        ]
    )
    for row, length in enumerate(lengths.tolist()):
        context[row, length:] = torch.randn_like(context[row, length:]) * 1000
    # Graph code must not synchronize device values to the host.
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("host read")):
        actual = model.propose_static(context, lengths, anchor, 7)
    torch.testing.assert_close(actual, expected)


def test_graph_replay_updates_lengths_features_and_anchors_without_recapture():
    model = make_model(architecture(2, 3, window=4))
    inputs = graph_module.LEagleGraphInputs.allocate(
        model, 257, 17, dtype=torch.float32, device="cpu"
    )
    backend = CPUReplayBackend()
    manager = graph_module.LEagleGraphRunner(model, inputs, 7, backend)
    context = torch.randn(1, 129, 16)
    anchor = torch.tensor([[3]])
    with pytest.raises(RuntimeError, match="not captured"):
        manager.propose(context, anchor, 7)
    manager.capture()
    captures = backend.captures
    pointers = (
        inputs.context.data_ptr(),
        inputs.features.data_ptr(),
        inputs.anchor.data_ptr(),
    )
    for length, token in [(129, 3), (1, 6), (257, 7), (5, 2)]:
        context = torch.randn(1, length, 16)
        anchor.fill_(token)
        expected = model.propose_context(context, anchor, 7)
        torch.testing.assert_close(manager.propose(context, anchor, 7), expected)
        features = torch.randn(3, 32)
        torch.testing.assert_close(
            manager.project_context(features), model.project_context(features)
        )
    assert manager.proposal_replays == manager.projection_replays == 4
    manager.capture()
    assert backend.captures == captures
    assert pointers == (
        inputs.context.data_ptr(),
        inputs.features.data_ptr(),
        inputs.anchor.data_ptr(),
    )
    with pytest.raises(ValueError, match="capacity"):
        manager.propose(torch.zeros(1, 258, 16), anchor, 7)
    with pytest.raises(ValueError, match="length"):
        manager.propose(context, anchor, 8)
    with pytest.raises(ValueError, match="capacity"):
        manager.project_context(torch.zeros(18, 32))


def test_graph_manager_can_be_recreated_after_memory_profiling(runtime):
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.full_draft = True
    proposer.model = make_model(architecture())
    proposer.num_speculative_steps = 3
    proposer.graph_inputs = graph_module.LEagleGraphInputs.allocate(
        proposer.model, 8, 4, dtype=torch.float32, device="cpu"
    )
    proposer.create_graph_backend = CPUReplayBackend
    mode = SimpleNamespace(has_full_cudagraphs=lambda: True)
    proposer.init_cudagraph_manager(mode)
    proposer.capture()
    assert isinstance(proposer.graph_runner, graph_base.CudaGraphManager)
    assert not proposer.graph_runner.needs_capture()
    inputs = proposer.graph_inputs
    proposer.graph_runner = None  # Framework profiling teardown.
    proposer.init_cudagraph_manager(mode)
    proposer.capture()
    assert proposer.graph_inputs is inputs
    assert proposer.graph_runner.proposal_replays == 0


@pytest.mark.parametrize("optimized", [False, True])
def test_full_draft_warmup_precedes_capture(runtime, optimized):
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.full_draft = True
    proposer.model = make_model(architecture(layers=1, loops=1))
    proposer.num_speculative_steps = 3
    proposer.draft_tokens = torch.empty((1, 3), dtype=torch.long)
    proposer.context = context_module.LEagleContext(
        1, 8, 16, dtype=torch.float32, device="cpu"
    )
    proposer.create_graph_backend = TreeCPUReplayBackend
    if optimized:
        proposer.execution = execution_module.LEagleExecution(
            proposer.model,
            proposer.context,
            4,
            3,
            execution_module.LEagleExecutionOptions(),
            dtype=torch.float32,
            device="cpu",
        )
    else:
        proposer.graph_inputs = graph_module.LEagleGraphInputs.allocate(
            proposer.model, 8, 4, dtype=torch.float32, device="cpu"
        )
    proposer.init_cudagraph_manager(SimpleNamespace(has_full_cudagraphs=lambda: True))
    graph = proposer.graph_runner
    aux = [torch.randn(2, 16), torch.randn(2, 16)]
    anchor = torch.tensor([[3]])

    def propose(request_id):
        batch = SimpleNamespace(
            num_reqs=1,
            req_ids=[request_id],
            idx_mapping_np=np.array([0]),
            positions=torch.arange(2),
            query_start_loc_np=np.array([0, 2]),
        )
        return proposer.propose(
            batch,
            None,
            None,
            None,
            aux,
            torch.ones(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            anchor,
            None,
            None,
            None,
        ).clone()

    with proposer.pre_capture_warmup_context():
        warmup_tokens = propose("warmup")
    assert graph.needs_capture()
    assert graph.projection_replays == graph.proposal_replays == 0
    with pytest.raises(RuntimeError, match="graphs were not captured"):
        propose("serving")
    proposer.capture()
    torch.testing.assert_close(propose("serving"), warmup_tokens)
    assert proposer.graph_runner is graph
    assert graph.projection_replays == graph.proposal_replays == 1


def test_full_draft_workspace_is_profiled_without_target_kv(runtime):
    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.full_draft = True
    proposer.num_speculative_steps = 3
    proposer.draft_tokens = torch.zeros((1, 3), dtype=torch.long)
    proposer.model = make_model(architecture())
    proposer.graph_inputs = graph_module.LEagleGraphInputs.allocate(
        proposer.model, 8, 4, dtype=torch.float32, device="cpu"
    )
    calls = []
    handle = proposer.model.lm_head.register_forward_hook(
        lambda *_args: calls.append(True)
    )
    proposer.propose(
        SimpleNamespace(num_reqs=1),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dummy_run=True,
        skip_attn_for_dummy_run=True,
        is_profile=True,
    )
    handle.remove()
    assert len(calls) == 3


@pytest.mark.parametrize(
    "layers,loops,norm,window,reduced,loop_mode,steps",
    [
        (1, 1, True, None, False, "full", 7),
        (1, 4, False, None, False, "full", 7),
        (2, 2, True, 4, True, "full", 7),
        (4, 1, False, None, True, "full", 7),
        (2, 2, False, 4, True, "attn", 15),
        (2, 2, True, None, False, "ffn", 15),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "candidate",
    [
        False,
        True,
        "low_rank",
    ],
)
def test_logits_match_real_training_code(
    layers,
    loops,
    norm,
    window,
    reduced,
    loop_mode,
    steps,
    dtype,
    candidate,
    monkeypatch,
):
    training_root = os.environ.get("LEAGLE_TRAINING_ROOT")
    if not training_root:
        pytest.skip("Set LEAGLE_TRAINING_ROOT for training/inference numerical parity")
    sys.path.insert(0, str(Path(training_root) / "src"))
    if sys.platform == "win32":
        # Load the real model modules without unrelated Linux file-transfer
        # imports in the training package's eager __init__ modules.
        for suffix in ("", ".models", ".models.eagle3", ".models.dflash"):
            name = "speculators" + suffix
            package = ModuleType(name)
            package.__path__ = [
                str(
                    Path(training_root)
                    / "src"
                    / "speculators"
                    / suffix.lstrip(".").replace(".", "/")
                )
            ]
            monkeypatch.setitem(sys.modules, name, package)
    from speculators.config import SpeculatorsConfig, VerifierConfig, reload_schemas
    from speculators.models.leagle import LEagleDraftModel, LEagleSpeculatorConfig
    from speculators.proposals.greedy import GreedyTokenProposalConfig

    reload_schemas()
    config = architecture(layers, loops, reduced, norm, window)
    config["loop_mode"] = loop_mode
    if candidate is True or candidate == "low_rank":
        config.update(
            candidate_head=True,
            candidate_head_rank=4,
            candidate_head_top_k=3,
            candidate_rerank=candidate != "low_rank",
        )
    decoder = Qwen3Config(**config["transformer_layer_config"])
    decoder._attn_implementation = "sdpa"
    training = LEagleDraftModel(
        LEagleSpeculatorConfig(
            **{**config, "transformer_layer_config": decoder},
            speculators_config=SpeculatorsConfig(
                algorithm="leagle",
                default_proposal_method="greedy",
                proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=steps)],
                verifier=VerifierConfig(
                    name_or_path=None, architectures=["Qwen3ForCausalLM"]
                ),
            ),
        )
    ).eval()
    with torch.no_grad():
        training.embed_tokens.weight.normal_(std=0.3)
        training.lm_head.weight.normal_(std=0.3)
    if reduced:
        selected = torch.arange(0, 24, 2)
        t2d = torch.zeros(24, dtype=torch.bool)
        t2d[selected] = True
        training.load_vocab_mappings(t2d, selected - torch.arange(12))
    saved_config = training.config.to_dict()
    converted = copy.deepcopy(saved_config["transformer_layer_config"])
    algos.update_leagle(saved_config, converted)
    inference = make_model(converted["leagle_config"])
    inference.load_weights(training.state_dict().items())
    assert converted["leagle_trained_speculative_tokens"] == steps
    training.to(dtype=dtype)
    inference.to(dtype=dtype)
    features, anchor = torch.randn(1, 9, 32, dtype=dtype), torch.tensor([[5]])
    expected, logits = training.propose(features, anchor, num_tokens=steps)
    actual_logits = []
    original_select = inference.select_greedy_token

    def record_selection(hidden):
        actual_logits.append(inference.compute_logits(hidden))
        return original_select(hidden)

    inference.select_greedy_token = record_selection
    actual = inference.propose_context(
        inference.project_context(features), anchor, steps
    )
    torch.testing.assert_close(actual, expected)
    tolerance = {"atol": 2e-6, "rtol": 2e-5} if dtype == torch.float32 else {}
    torch.testing.assert_close(torch.cat(actual_logits, 1), logits, **tolerance)

    def check_padded_rollout_logits():
        actual = torch.cat(actual_logits, 1)
        if dtype == torch.bfloat16 and window is not None:
            # Changing the key count changes the BF16 SDPA reduction order.
            # Check the candidate support and normalize errors by each row's scale.
            finite = logits.isfinite()
            assert torch.equal(actual.isfinite(), finite)
            actual = actual.float().masked_fill(~finite, 0)
            expected = logits.float().masked_fill(~finite, 0)
            scale = expected.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            torch.testing.assert_close(
                actual / scale, expected / scale, atol=0.03, rtol=0
            )
        else:
            torch.testing.assert_close(actual, logits, **tolerance)

    # The same real training logits must hold with padded static graph inputs.
    actual_logits.clear()
    padded = torch.randn(1, 16, 16, dtype=dtype) * 100
    padded[:, :9] = inference.project_context(features)
    lengths = torch.tensor([9])
    actual = inference.propose_static(padded, lengths, anchor, steps)
    torch.testing.assert_close(actual, expected)
    check_padded_rollout_logits()
    # FFN repeats must not allocate draft KV. Attention repeats must each
    # preserve their own KV history in the reused static workspace.
    actual_logits.clear()
    workspace = inference.allocate_static_kv(1, 16, steps, dtype=dtype, device="cpu")
    assert len(workspace.draft) == training.config.attention_depth
    context_kvs = inference.prepare_context_kv(padded, torch.arange(16)[None])
    actual = inference.propose_cached(
        padded[:, 8:9], context_kvs, lengths, anchor, steps, workspace
    )
    torch.testing.assert_close(actual, expected)
    check_padded_rollout_logits()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduced", [False, True])
@torch.inference_mode()
def test_candidate_selection_loader_ties_and_dense_override(dtype, reduced):
    config = architecture(1, 2, reduced=reduced)
    config.update(candidate_head=True, candidate_head_rank=4, candidate_head_top_k=3)
    converted = copy.deepcopy(config["transformer_layer_config"])
    algos.update_leagle(config, converted)
    assert converted["leagle_config"]["candidate_head"] is True
    model = make_model(converted["leagle_config"]).to(dtype)
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    if reduced:
        checkpoint["d2t"] = torch.arange(12)
    model.load_weights(checkpoint.items())
    hidden = torch.randn(2, 1, 16, dtype=dtype)
    expected = model.compute_logits(hidden).argmax(-1)
    # Candidate inference must never execute the full dense LM-head module.
    with patch.object(
        model.lm_head, "forward", side_effect=AssertionError("dense head called")
    ):
        torch.testing.assert_close(model.select_greedy_token(hidden), expected)
        # Exact scores tied at zero: unsorted candidate order must not affect ID.
        model.lm_head.weight.zero_()
        torch.testing.assert_close(
            model.select_greedy_token(hidden), model.compute_logits(hidden).argmax(-1)
        )
    broken = dict(checkpoint)
    del broken["candidate_head.down_proj.weight"]
    with pytest.raises(ValueError, match="Missing LEAGLE"):
        model.load_weights(broken.items())
    broken = dict(checkpoint)
    broken["candidate_head.up_proj.weight"] = torch.full_like(
        broken["candidate_head.up_proj.weight"], float("nan")
    )
    with pytest.raises(ValueError, match="finite"):
        model.load_weights(broken.items())
    model.load_weights(checkpoint.items())
    model.configure_candidate_head(enabled=False)
    torch.testing.assert_close(model.compute_logits(hidden), model.lm_head(hidden))
    dense = make_model(architecture())
    with pytest.raises(ValueError, match="no trained candidate"):
        dense.configure_candidate_head(enabled=True)
    with pytest.raises(ValueError, match="requires an enabled"):
        dense.configure_candidate_head(top_k=3)


@pytest.mark.parametrize(
    "key,value",
    [
        ("candidate_head_rank", 0),
        ("candidate_head_rank", 17),
        ("candidate_head_top_k", 0),
        ("candidate_head_top_k", 25),
    ],
)
def test_invalid_candidate_geometry_rejected(key, value):
    config = architecture()
    config.update(candidate_head=True, candidate_head_rank=4, candidate_head_top_k=3)
    config[key] = value
    with pytest.raises(ValueError, match="candidate"):
        make_model(config)


def test_verdict_event_waits_after_projection_before_verdict_use(runtime):
    events = []

    class Ticket:
        def synchronize(self):
            events.append("wait")

    class Pending:
        def __init__(self, value):
            self.value = value

        def tolist(self):
            assert events[-1] == "wait"
            return self.value

    def begin(*_):
        events.append("copies")
        return Ticket(), [Pending([2]), Pending([1]), Pending([5, 6, 7, 8])]

    def project(*_):
        events.append("project")

    def update(updates, _runner):
        assert updates == [(3, "a", 5, 0, 2)]
        events.append("update")

    def propose(active, _last, result, count, _runner):
        assert active == [(0, 3)] and count == 3
        events.append("draft")
        return result

    proposer = runtime.LEagleSpeculator.__new__(runtime.LEagleSpeculator)
    proposer.full_draft = True
    proposer.graph_runner = object()
    proposer.draft_tokens = torch.empty(1, 3, dtype=torch.long)
    proposer.num_speculative_steps = 3
    proposer.model = SimpleNamespace(target_layer_ids=[1])
    proposer.execution = SimpleNamespace(
        fast_dispatch=True,
        begin_verdicts=begin,
        project=project,
        update_batch=update,
        propose=propose,
    )
    batch = SimpleNamespace(
        req_ids=["a"],
        num_reqs=1,
        positions=torch.arange(5, 9),
        query_start_loc_np=np.array([0, 4]),
        idx_mapping_np=np.array([3]),
    )
    proposer.propose(
        batch,
        {},
        {},
        None,
        [torch.empty(4, 16)],
        torch.tensor([1]),
        torch.tensor([2]),
        None,
        None,
        None,
        None,
    )
    assert events == ["copies", "project", "wait", "update", "draft"]


def test_verdict_handoff_skips_mixed_devices_and_different_active_device():
    state = execution_module.LEagleExecution.__new__(execution_module.LEagleExecution)
    state.fast_dispatch = True
    state.features = torch.empty(2, device="meta")
    local = torch.empty(3, device="meta", dtype=torch.long)
    host = torch.empty(3, dtype=torch.long)
    assert state.begin_verdicts(host, local, local) is None
    assert state.begin_verdicts(local.float(), local, local) is None
    assert state.begin_verdicts(local[:, None], local, local) is None
    other = SimpleNamespace(current_device=lambda: 1)
    with patch.object(torch, "get_device_module", return_value=other):
        assert state.begin_verdicts(local, local, local) is None


@pytest.mark.parametrize("local_heads", [(1,), (2, 3, 2), (1, 4)])
@torch.inference_mode()
def test_physical_updates_use_each_layers_local_geometry(local_heads):
    # Some ranks own a single replicated KV head. Other layers can have
    # different head widths despite sharing the same number of local heads.
    model = SimpleNamespace(
        fc=SimpleNamespace(in_features=9),
        layers=[
            SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=h, head_dim=7 + i))
            for i, h in enumerate(local_heads)
        ],
        validate_static_rollout=lambda: None,
    )
    opts = dict(dtype=torch.bfloat16, device="cpu")
    state = execution_module.LEagleExecution(
        model,
        context_module.LEagleContext(5, 7, 13, **opts),
        17,
        15,
        execution_module.LEagleExecutionOptions(static_draft_kv=False),
        **opts,
    )
    state.projected.normal_()
    for pair in state.new_kv:
        for value in pair:
            value.normal_()
    state.fast_dispatch = True
    original = copy.deepcopy(state)
    writes = []

    def scatter(target, rows, values):
        assert target.is_contiguous() and rows.is_contiguous()
        writes.append(rows.numel())
        target.index_copy_(0, rows.flatten(), values)

    assert state.prepare_flat_kv_update(scatter)
    # Include a non-monotone source, a short tail and a re-used slot.
    for updates in (
        [(4, "a", 0, 14, 17), (0, "b", 0, 0, 4), (2, "c", 0, 7, 9)],
        [(0, "d", 0, 5, 7), (2, "c", 1, 9, 15)],
    ):
        original.update_batch(updates)
        state.update_batch(iter(updates))
        for old, new in zip(original.prefix_storage, state.prefix_storage):
            for a, b in zip(old, new):
                assert torch.equal(a, b)
        assert torch.equal(original.context_storage, state.context_storage)
    assert sorted(writes) == sorted(
        size * heads for size in (9, 8) for heads in local_heads for _ in range(2)
    )
    # A new graph may have a different projection buffer or layout.
    src = state.new_kv[0][0]
    wrong = torch.empty_like(src, dtype=torch.float32)
    for invalid in (wrong, src[..., 1:], src[:, :, :-1], src[0]):
        state.new_kv = ((invalid, state.new_kv[0][1]), *state.new_kv[1:])
        assert not state.prepare_flat_kv_update(scatter)
        assert state.flat_kv_update is None


@pytest.mark.parametrize(
    "steps,hidden,heads,rank,vocab",
    [(1, 16, 1, 4, 31), (7, 32, 2, 8, 64), (15, 48, 3, 12, 71)],
)
@torch.inference_mode()
def test_batched_cached_draft_matches_original_across_shapes(
    steps, hidden, heads, rank, vocab
):
    config = architecture(2, 1)
    config["transformer_layer_config"].update(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_attention_heads=hidden // 4,
        num_key_value_heads=heads,
    )
    config.update(
        draft_vocab_size=vocab,
        candidate_head=True,
        candidate_head_rank=rank,
        candidate_head_top_k=3,
        candidate_rerank=False,
    )
    model = make_model(config).to(torch.bfloat16)
    model.configure_inference(fused_projections=True, grouped_decode=True)
    opts = dict(dtype=torch.bfloat16, device="cpu")
    state = execution_module.LEagleExecution(
        model,
        context_module.LEagleContext(5, 17, hidden, **opts),
        25,
        steps,
        execution_module.LEagleExecutionOptions(),
        **opts,
    )
    features = torch.randn(16, model.fc.in_features, **opts)
    positions = torch.tensor([*range(8), *range(7), 0])
    anchors = torch.arange(1, 6).view(5, 1)
    updates = [(4, "a", 0, 0, 8), (0, "b", 0, 8, 15), (2, "c", 0, 15, 16)]
    outputs = []
    for fast in (False, True):
        state.fast_dispatch = fast
        if fast:

            def scatter(target, rows, values):
                target.index_copy_(0, rows.flatten(), values)

            assert state.prepare_flat_kv_update(scatter)
        manager = execution_module.LEagleOptimizedGraphRunner(
            state, TreeCPUReplayBackend()
        )
        manager.capture()
        for pair in state.prefix_kv:
            for t in pair:
                t.zero_()
        state.context.values.zero_()
        state.project(features, positions, manager)
        state.update_batch(updates, manager)
        result = torch.full((4, steps), -1, dtype=torch.long)
        state.propose([(0, 4), (1, 0), (3, 2)], anchors, result, steps, manager)
        assert torch.all(result[2] == -1) and torch.all(result[[0, 1, 3]] >= 0)
        outputs.append(result)
    assert torch.equal(*outputs)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("fast_dispatch", [False, True])
@pytest.mark.parametrize("flat", [False, True])
@torch.inference_mode()
def test_sixteen_request_cache_update_is_one_replay_and_validation_is_atomic(
    full, fast_dispatch, flat
):
    model = make_model(architecture(1, 1))
    context = context_module.LEagleContext(16, 8, 16, dtype=torch.float32, device="cpu")
    execution = execution_module.LEagleExecution(
        model,
        context,
        64,
        3,
        execution_module.LEagleExecutionOptions(),
        dtype=torch.float32,
        device="cpu",
    )
    execution.fast_dispatch = fast_dispatch
    if flat:
        writes = []

        def scatter(target, indices, rows):
            assert target.is_contiguous()
            writes.append(indices.numel())
            target.index_copy_(0, indices.flatten(), rows)

        assert execution.prepare_flat_kv_update(scatter)
    context.values.fill_(13)
    for pair in execution.prefix_kv:
        for tensor in pair:
            tensor.fill_(17)
    manager = None
    if full:
        manager = execution_module.LEagleOptimizedGraphRunner(
            execution, TreeCPUReplayBackend()
        )
        manager.capture()
    # 48 valid tokens round up to a 64-token graph, exceeding one request's
    # 8-token capacity. Padding must use multiple distinct private sink rows.
    features = torch.randn(64, 32)
    execution.project(features, torch.arange(64) % 3, manager)
    if flat:
        writes.clear()
    updates = [(slot, str(slot), 0, slot * 3, slot * 3 + 3) for slot in range(16)]
    execution.update_batch(updates, manager)
    if flat:
        # Eager uses 48 live positions. FULL replays the entire 64-row bucket.
        assert writes == ([] if full else [96, 96])
        writes.clear()
    if full:
        assert manager.update_replays == 1
        staged = execution.update_metadata[:64]
        assert (staged[48:, 0] >= 16).all()
        destinations = staged[:, 0] * 8 + staged[:, 1]
        assert destinations.unique().numel() == 64
    for slot in range(16):
        source = slice(slot * 3, slot * 3 + 3)
        torch.testing.assert_close(
            context.values[slot, :3], execution.projected[source]
        )
        assert (context.values[slot, 3:] == 13).all()
        for cached, new in zip(execution.prefix_kv, execution.new_kv):
            for storage, values in zip(cached, new):
                torch.testing.assert_close(
                    storage[slot : slot + 1, :, :3], values[:, :, source]
                )
                assert (storage[slot, :, 3:] == 17).all()
    snapshot = context.values.clone()
    ids, lengths = context.request_ids.copy(), context.lengths.copy()
    # A valid first request followed by a context gap must not partially
    # advance host lengths or write device data for either request.
    with pytest.raises(RuntimeError, match="missing target context"):
        execution.update_batch([(0, "0", 3, 0, 1), (1, "1", 6, 1, 2)], manager)
    with pytest.raises(ValueError, match="distinct"):
        execution.update_batch([(0, "0", 3, 0, 1), (0, "0", 4, 1, 2)], manager)
    assert context.lengths == lengths and context.request_ids == ids
    torch.testing.assert_close(context.values, snapshot)
    execution.update_batch([], manager)
    if full:
        assert manager.update_replays == 1
    # Reorder slots, replace one request, and advance others in one batch.
    updates = [
        (
            slot,
            "replacement" if slot == 2 else str(slot),
            0 if slot == 2 else 3,
            15 - slot,
            16 - slot,
        )
        for slot in reversed(range(16))
    ]
    execution.update_batch(updates, manager)
    if flat:
        assert writes == [32, 32]  # 16 slots, 2 local KV heads, K and V.
    for slot, _request_id, start, begin, end in updates:
        torch.testing.assert_close(
            context.values[slot, start : start + 1], execution.projected[begin:end]
        )
        for cached, new in zip(execution.prefix_kv, execution.new_kv):
            for storage, values in zip(cached, new):
                torch.testing.assert_close(storage[slot, :, start], values[0, :, begin])
    assert context.lengths[2] == 1 and context.request_ids[2] == "replacement"
    if full:
        assert manager.update_replays == 2
    if flat:
        assert not execution.prepare_flat_kv_update(None)
        execution.prefix_storage = tuple(
            tuple(t.contiguous() for t in pair) for pair in execution.prefix_storage
        )
        assert not execution.prepare_flat_kv_update(scatter)
        assert execution.flat_kv_update is None


@torch.inference_mode()
@pytest.mark.parametrize("release", [False, True])
def test_private_quantized_head_dispatch_and_restart_guards(release):
    model = make_model(architecture(1, 1))
    checkpoint = {key: value.clone() for key, value in model.state_dict().items()}
    source = weakref.ref(model.lm_head.weight)

    class PrivateHead(torch.nn.Module):
        hidden_size, vocab_size = 16, 24

        def forward(self, hidden):
            # Controlled logits distinguish the private path from the dense head.
            output = hidden.new_zeros(*hidden.shape[:-1], self.vocab_size)
            output[..., 7] = 1
            return output

    model.set_quantized_lm_head(PrivateHead(), release_source=release)
    assert (source() is None) == release
    with pytest.raises(ValueError, match="restart"):
        model.set_quantized_lm_head(PrivateHead())
    hidden = torch.randn(2, 1, 16)
    if release:
        assert model.lm_head is None
        assert (model.select_greedy_token(hidden) == 7).all()
    else:
        with patch.object(
            model.lm_head, "forward", side_effect=AssertionError("dense head called")
        ):
            assert (model.select_greedy_token(hidden) == 7).all()
    assert set(checkpoint) - set(model.state_dict()) == (
        {"lm_head.weight"} if release else set()
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, checkpoint[name])
    with pytest.raises(ValueError, match="restart"):
        model.load_weights(checkpoint.items())
    with pytest.raises(ValueError, match="cannot combine"):
        model.configure_candidate_head(enabled=True)
    config = architecture(1, 1)
    config.update(candidate_head=True, candidate_head_rank=4, candidate_head_top_k=3)
    candidate = make_model(config)
    with pytest.raises(ValueError, match="cannot combine"):
        candidate.set_quantized_lm_head(PrivateHead())


@torch.inference_mode()
@pytest.mark.parametrize("rerank", [False, True])
@pytest.mark.parametrize("release", [False, True])
def test_trained_candidate_quantization_routes_and_releases_sources(rerank, release):
    config = architecture(1, 1)
    config.update(
        candidate_head=True,
        candidate_head_rank=8,
        candidate_head_top_k=3,
        candidate_rerank=rerank,
    )
    model = make_model(config)
    hidden = torch.randn(2, 1, 16)
    expected = model.select_greedy_token(hidden)
    source = weakref.ref(model.candidate_head.up_proj.weight)
    dense_source = weakref.ref(model.lm_head.weight)
    dense = model.lm_head.weight.clone()
    down = model.candidate_head.down_proj.weight.clone()

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vocab_size, self.hidden_size = (
                model.candidate_head.up_proj.weight.shape
            )
            self.register_buffer("weight", model.candidate_head.up_proj.weight.clone())

        def forward(self, reduced):
            return torch.nn.functional.linear(reduced, self.weight)

    head = Projection()
    head.hidden_size += 1
    with pytest.raises(ValueError, match="geometry"):
        model.set_quantized_candidate_head(head, release_source=release)
    assert model.candidate_head.up_proj is not None
    head.hidden_size -= 1
    model.set_quantized_candidate_head(head, release_source=release)
    assert model.has_quantized_candidate_head
    assert (source() is None) == release
    assert (dense_source() is None) == (release and not rerank)
    torch.testing.assert_close(model.select_greedy_token(hidden), expected)
    torch.testing.assert_close(model.candidate_head.down_proj.weight, down)
    if model.lm_head is not None:
        torch.testing.assert_close(model.lm_head.weight, dense)
    for change in (
        lambda: model.set_quantized_candidate_head(head),
        lambda: model.configure_output_head(enabled=True),
        lambda: model.configure_candidate_head(enabled=False),
        lambda: model.load_weights([]),
    ):
        with pytest.raises(ValueError, match="restart"):
            change()
    missing = make_model(architecture(1, 1))
    with pytest.raises(ValueError, match="trained head"):
        missing.set_quantized_candidate_head(head)


@pytest.mark.parametrize(
    "field,value,message",
    [("num_attention_heads", 3, "heads"), ("intermediate_size", 33, "projection")],
)
def test_tp_rejects_incompatible_training_geometry(field, value, message):
    config = architecture()
    config["transformer_layer_config"][field] = value
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(leagle_config=config)
            )
        ),
    )
    with pytest.raises(ValueError, match=message):
        model_module.LEagleDraftModel(
            vllm_config=cfg, tp_group=SimpleNamespace(world_size=2, rank_in_group=0)
        )


class ThreadTPCollectives:
    """CPU algebra simulator; native tests must validate actual HCCL/NCCL graphs."""

    def __init__(self, size):
        self.size = size
        self.barrier = Barrier(size, timeout=30)
        self.inputs = [None] * size
        self.output = None

    def group(self, rank):
        def collective(kind, tensor, dim=-1):
            self.inputs[rank] = (kind, tensor.detach().clone(), dim)
            self.barrier.wait()
            if rank == 0:
                assert all(item[0] == kind for item in self.inputs)
                values = [item[1] for item in self.inputs]
                self.output = (
                    torch.cat(values, dim=dim)
                    if kind == "gather"
                    else values[0]
                    if kind == "broadcast"
                    else torch.stack(values).sum(0)
                )
            self.barrier.wait()
            output = self.output.clone()
            self.barrier.wait()
            return output

        return SimpleNamespace(
            world_size=self.size,
            rank_in_group=rank,
            all_reduce=lambda tensor: collective("sum", tensor),
            all_gather=lambda tensor, dim=-1: collective("gather", tensor, dim),
            broadcast=lambda tensor, src=0: collective("broadcast", tensor),
        )

    def run(self, function):
        def safe(rank):
            try:
                return function(rank)
            except BaseException:
                self.barrier.abort()
                raise

        with ThreadPoolExecutor(max_workers=self.size) as pool:
            futures = [pool.submit(safe, rank) for rank in range(self.size)]
            return [future.result(timeout=60) for future in futures]


@torch.inference_mode()
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize(
    "head",
    [
        "dense",
        "candidate",
        "quant",
        "candidate_quant",
        "candidate_quant_direct",
    ],
)
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_tp_checkpoint_shards_and_rollouts_match_dense(tp, head, kv_heads):
    config = architecture(2, 2, reduced=False, window=8)
    config["transformer_layer_config"].update(
        vocab_size=70, num_key_value_heads=kv_heads, attention_bias=True
    )
    config["draft_vocab_size"] = 37
    if head in ("candidate", "candidate_quant", "candidate_quant_direct"):
        config.update(
            candidate_head=True,
            candidate_head_rank=8,
            candidate_head_top_k=5,
            candidate_rerank=head != "candidate_quant_direct",
        )
    baseline = make_model(config)
    checkpoint = {
        name: tensor.clone() for name, tensor in baseline.state_dict().items()
    }
    hub = ThreadTPCollectives(tp)
    models = []
    for rank in range(tp):
        hf = SimpleNamespace(leagle_config=config)
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=hf)
            ),
        )
        model = model_module.LEagleDraftModel(
            vllm_config=cfg, tp_group=hub.group(rank)
        ).eval()
        model.load_weights(checkpoint.items())
        assert model.layers[0].self_attn.q_proj.out_features == 16 // tp
        assert model.layers[0].self_attn.num_kv_heads == max(1, kv_heads // tp)
        assert model.layers[0].mlp.gate_proj.out_features == 32 // tp
        assert model.lm_head.weight.shape == (32, 16)
        assert model.embed_tokens.weight.shape == (model.tp.vocab_rows(70), 16)
        models.append(model)

    context = torch.randn(2, 5, 16)
    anchor = torch.tensor([[69], [2]])
    hidden = torch.randn(2, 1, 16)
    for fused in (False, True):
        baseline.configure_inference(fused_projections=fused)
        expected = baseline.propose_context(context, anchor, 3)
        expected_logits = baseline.compute_logits(hidden)

        @torch.inference_mode()
        def rollout(rank, fused=fused):
            model = models[rank]
            model.configure_inference(fused_projections=fused)
            return model.propose_context(context, anchor, 3), model.compute_logits(
                hidden
            )

        for proposals, logits in hub.run(rollout):
            torch.testing.assert_close(proposals, expected)
            torch.testing.assert_close(logits, expected_logits, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "tp,kv_heads,dtype",
    [(2, 4, torch.float32), (2, 2, torch.bfloat16), (4, 1, torch.float32)],
)
@torch.inference_mode()
def test_tp_fast_updates_match_dense_with_sharded_or_replicated_kv(tp, kv_heads, dtype):
    config = architecture(1, 1)
    config["transformer_layer_config"].update(num_key_value_heads=kv_heads)
    config.update(
        candidate_head=True,
        candidate_head_rank=8,
        candidate_head_top_k=3,
        candidate_rerank=False,
    )
    dense = make_model(config).to(dtype=dtype)
    hub = ThreadTPCollectives(tp)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(leagle_config=config)
            )
        ),
    )
    models = []
    for rank in range(tp):
        model = model_module.LEagleDraftModel(
            vllm_config=cfg, tp_group=hub.group(rank)
        ).eval()
        model.to(dtype=dtype)
        model.load_weights(dense.state_dict().items())
        model.configure_inference(fused_projections=True, grouped_decode=True)
        models.append(model)

    features = torch.randn(8, dense.fc.in_features, dtype=dtype)
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    anchors = torch.tensor([[5], [3]])
    expected = torch.cat(
        [
            dense.propose_context(
                dense.project_context(features[part])[None], anchors[slot : slot + 1], 7
            )
            for part, slot in ((slice(0, 5), 1), (slice(5, 8), 0))
        ]
    )

    @torch.inference_mode()
    def run(rank):
        opts = dict(device="cpu", dtype=dtype)
        state = execution_module.LEagleExecution(
            models[rank],
            context_module.LEagleContext(2, 9, 16, **opts),
            16,
            7,
            execution_module.LEagleExecutionOptions(),
            **opts,
        )
        state.fast_dispatch = True

        def scatter(target, rows, values):
            target.index_copy_(0, rows.flatten(), values)

        assert state.prepare_flat_kv_update(scatter)
        manager = None
        if dtype == torch.bfloat16:
            manager = execution_module.LEagleOptimizedGraphRunner(
                state, TreeCPUReplayBackend()
            )
            manager.capture()
        state.project(features, positions, manager)
        state.update_batch([(1, "a", 0, 0, 5), (0, "b", 0, 5, 8)], manager)
        result = torch.full((2, 7), -1, dtype=torch.long)
        return state.propose([(0, 1), (1, 0)], anchors, result, 7, manager)

    with patch.object(
        model_module, "_single_token_gqa", wraps=model_module._single_token_gqa
    ) as grouped:
        outputs = hub.run(run)
    if dtype == torch.bfloat16:
        # Each TP=2 shard must keep one KV head for its two query heads.
        assert grouped.called
        query, key, value, _ = grouped.call_args.args
        assert query.size(1) == 2 and key.size(1) == value.size(1) == 1
    for tokens in outputs:
        assert torch.equal(tokens, expected)


def _gloo_tp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:

        def reduce(tensor):
            result = tensor.clone()
            dist.all_reduce(result)
            return result

        def gather(tensor, dim=-1):
            parts = [torch.empty_like(tensor) for _ in range(2)]
            dist.all_gather(parts, tensor)
            return torch.cat(parts, dim=dim)

        def broadcast(tensor, src=0):
            result = tensor.clone()
            dist.broadcast(result, src=src)
            return result

        group = SimpleNamespace(
            world_size=2,
            rank_in_group=rank,
            ranks=[0, 1],
            cpu_group=dist.group.WORLD,
            all_reduce=reduce,
            all_gather=gather,
            broadcast=broadcast,
        )
        config = architecture(2, 2, window=8)
        config["transformer_layer_config"].update(
            vocab_size=70, num_key_value_heads=1, attention_bias=True
        )
        config.update(
            draft_vocab_size=37,
            candidate_head=True,
            candidate_head_rank=8,
            candidate_head_top_k=5,
        )
        baseline = make_model(config)
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(leagle_config=config)
                )
            ),
        )
        shard = model_module.LEagleDraftModel(vllm_config=cfg, tp_group=group).eval()
        shard.load_weights(baseline.state_dict().items())
        assert sum(p.numel() for p in shard.parameters()) < sum(
            p.numel() for p in baseline.parameters()
        )
        context = torch.randn(2, 5, 16)
        anchor = torch.tensor([[69], [2]])
        lengths = torch.tensor([5, 3])
        with torch.inference_mode():
            for head in (
                "dense",
                "candidate",
            ):
                for model in (baseline, shard):
                    model.configure_candidate_head(enabled=head == "candidate")
                    model.configure_inference(fused_projections=True)
                expected = baseline.propose_static(context, lengths, anchor, 3)
                actual = shard.propose_static(context, lengths, anchor, 3)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    shard._coarse_logits(context)
                    if head != "dense"
                    else shard.compute_logits(context),
                    baseline._coarse_logits(context)
                    if head != "dense"
                    else baseline.compute_logits(context),
                    atol=2e-5,
                    rtol=2e-5,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires Gloo")
def test_two_process_tp_rollouts_match_dense(tmp_path):
    """Real CPU collectives catch ordering/deadlock bugs, not NPU graph behavior."""
    processes = []
    logs = []
    try:
        for rank in range(2):
            log = (tmp_path / f"rank_{rank}.log").open("w+", encoding="utf-8")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--tp-worker",
                        str(rank),
                        (tmp_path / "rendezvous").as_uri(),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        for process in processes:
            process.wait(timeout=180)
        for process, log in zip(processes, logs):
            log.seek(0)
            assert process.returncode == 0, log.read()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
        for log in logs:
            log.close()


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_private_graph_capture_uses_tp_communicator_context(device_type, monkeypatch):
    module = ModuleType("vllm.distributed.parallel_state")
    module.GraphCaptureContext = lambda stream: SimpleNamespace(stream=stream)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    stream = SimpleNamespace(wait_stream=lambda _: None)
    entries = []

    @contextmanager
    def capture(context):
        assert context.stream is stream
        entries.append("enter")
        yield
        entries.append("exit")

    api = SimpleNamespace(
        graph_pool_handle=lambda: object(),
        Stream=lambda **_: stream,
        current_stream=lambda _: stream,
        stream=lambda _: nullcontext(),
        graph=lambda *args, **kwargs: nullcontext(),
    )
    backend = graph_module.NativeLEagleGraphBackend(
        api, SimpleNamespace(type=device_type), object
    )
    backend.tp_group = SimpleNamespace(graph_capture=capture)
    calls = []

    def forward():
        assert bool(entries) == (device_type == "cuda")
        calls.append(1)
        return len(calls)

    _, output = backend.capture(forward)
    assert output == 3
    assert entries == (["enter", "exit"] if device_type == "cuda" else [])


if __name__ == "__main__":
    if sys.argv[1] != "--tp-worker":
        raise ValueError("Expected --tp-worker")
    _gloo_tp_worker(int(sys.argv[2]), sys.argv[3])
