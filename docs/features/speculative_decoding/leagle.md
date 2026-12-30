# LEAGLE

LEAGLE is an autoregressive Qwen3 drafter with target-feature KV injection and
shared decoder loops. Use a `looped_eagle` training checkpoint whose
`speculators_model_type` is `leagle`. EAGLE3 and MMUSE checkpoints are different
architectures and cannot be substituted.

```bash
vllm serve /path/to/Qwen3-4B \
  --enforce-eager --no-enable-prefix-caching \
  --tensor-parallel-size 1 --max-num-seqs 1 --max-model-len 4096 \
  --speculative-config '{"method":"leagle","model":"/path/to/leagle/checkpoints/checkpoint_best","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
```

Use the verifier checkpoint used during training. Physical depth, loop count,
loop mode, normalization, attention geometry/windows and auxiliary feature indices come
from the saved training config. They are not inferred from the directory name.
HF auxiliary indices are preserved, including embedding slot zero; capture is
sorted and features are reordered back to the checkpoint's concatenation order.
Draft vocabulary mappings use `absolute_target_id = draft_id + d2t[draft_id]`.
Weights load by their original training names, with missing weights and invalid
mappings rejected. No `speculators` package is needed for serving.

Each proposal step fuses the bonus or known token with the previous draft state.
The checkpoint's `loop_mode` determines how each token traverses the decoder.

- `full` repeats the entire stack `num_loops` times. Older checkpoints default to this mode.
- `attn` repeats each physical layer's attention `num_loops` times before its FFN.
- `ffn` runs each physical layer's attention once, then repeats its FFN `num_loops` times.

Each attention call has its own draft KV history. The verified target context stays
fixed during a proposal round. Context K/V projections are reused by all loops and
draft token steps in that round. Rejected target positions are excluded from
the next round; partial prefills accumulate context without emitting proposals.

Omit `num_speculative_tokens` to use the checkpoint's saved proposal length,
such as 15 for a longer-rollout finetune. An explicit value overrides the saved
length. Checkpoints without proposal metadata require an explicit value.

Both eager and FULL rollouts call the same public single-step `model(...)`
interface. `forward(input_ids, positions, *, hidden_states, context_kvs,
attention_masks, past_draft_kv=None)` returns `LEagleForwardOutput` containing
normalized `hidden_states` for `compute_logits`, `recurrent_state` for the next
token, and immutable `past_draft_kv` per attention call. Context K/V is
prepared incrementally from verified target features by the serving executor.
The caller provides visibility masks and
performs token selection after `compute_logits`.

This interface requires LEAGLE-specific context and recurrent state. Serving
still uses `LEagleSpeculator`; this does not turn the drafter into a standalone
language model or enable generic EAGLE3 paged attention. Checkpoint tensor names
and FULL graph boundaries are unchanged by the single-step interface.

The implementation uses Model Runner V2, PyTorch SDPA, equal target/draft TP,
PP=DCP=PCP=1, and greedy draft proposals. Target sampling still uses
vLLM's normal verifier/rejection sampler; greedy draft probabilities are one-hot.
Prefix caching, target LoRA, watermarking, quantized drafts, parallel drafting
and adaptive verification are rejected. Draft attention still uses dense KV.

## Disaggregated prefill on Ascend

Remote KV transfer requires an adapter that also transfers LEAGLE context.
The paired Ascend plugin implements this for MooncakeConnectorV2 pull.
Both engines need the same target, LEAGLE checkpoint, TP size and BF16
cache format. Keep prefix caching and async scheduling disabled. The launcher
is in the Ascend repository at
`examples/disaggregated_prefill_v1/launch_leagle_pd.py`.

By default the producer stores the draft keys and values it already computed
in an extra paged cache layer, including prefill chunks that produce no
proposals. Each decode rank pulls the corresponding prefill rank's pages.
It copies the scheduled prefix into the draft attention buffers in bounded
chunks, then appends the locally computed suffix. The scheduled prefix can be
shorter than the prompt. Only the new suffix needs a draft KV projection.

To compare with the previous behavior, pass `--projected-prefix` on both
engines, or set `kv_connector_extra_config.leagle_transfer_draft_kv` to
`false` on both sides. This transfers projected auxiliary hidden states and
rebuilds the prefix KV on decode. The two formats have different cache layer
names and cannot be mixed. Draft KV can take more or fewer bytes than the
projected features depending on the physical layer count and local KV heads.

## Tensor parallelism

Set `tensor_parallel_size=2` on the LLM (or `--tensor-parallel-size 2`). Draft TP
defaults to the target TP; an explicit `draft_tensor_parallel_size` must equal
it. A full training checkpoint is loaded directly: each worker slices its
parameters at load time, without an offline checkpoint conversion.

- Q/K/V and context/draft KV are partitioned by attention heads. When TP exceeds
  the KV head count, KV heads are replicated across the appropriate ranks.
- MLP gate/up projections split the intermediate dimension; down and attention
  output projections reduce partial outputs, with output bias added once.
- Embedding, LM head and candidate up-projections split vocabulary rows.
  Local vocabulary partitions are padded to multiples of 32 and padding is
  removed before global selection. Norms, feature/recurrent projections,
  candidate down-projections and draft-to-target token maps are replicated.
- Full/coarse logits are gathered over vocabulary. Candidate IDs are broadcast
  from rank zero to resolve TopK tie ambiguity, then exact scores are reduced
  from the owning vocabulary shards. Candidate rescoring never gathers the
  original dense weight matrix.
- W8A8 quantizes the local full-head or trained candidate up-projection;
  optional source release retains the same semantics.

Attention head and MLP dimensions must be compatible with TP. Mixed target/draft
TP, sequence parallel features, PP/DCP/PCP and distributed checkpoint export are
not supported. Target features/recurrent state remain full hidden vectors, so
not every buffer shrinks with TP. TP=1 retains its dense operator paths.

Eager and FULL use the same sharded model. Collectives participate in draft
graphs; CUDA enters the TP communicator capture context on the private stream,
while Ascend uses the native HCCL operations. CPU TP=2/4 algebra tests and a
two-process Gloo rollout test cover checkpoint slicing and collectives.
NCCL/HCCL graph correctness, real-checkpoint acceptance and TPOT require native
hardware validation; multi-TP is not a performance guarantee at batch=1.

For FULL target and draft graphs, remove `--enforce-eager` and add:

```bash
--compilation-config '{"cudagraph_mode":"FULL"}'
```

`FULL_DECODE_ONLY` also works: target prefill stays eager and target verification
uses FULL graphs. Leave draft `enforce_eager` unset or set it to false. Setting
draft `enforce_eager=true` keeps target FULL but runs the drafter eagerly.
The target uses the framework's existing FULL capture and auxiliary hidden-state
outputs. The draft captures target-feature FC/RMSNorm projection in token-count
buckets, and complete K-token autoregressive rollouts in context-length buckets.
Each rollout includes all shared loops, draft KV, output
normalization, LM head, argmax and vocabulary mapping. Dynamic context lengths
are device tensors; padding and rejected tail positions remain masked. RoPE
variants that resize their cache at runtime are rejected for draft FULL.

For Qwen3.6-35B-A3B with a matching LEAGLE checkpoint, use
`--language-model-only` and
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
The hybrid Gated DeltaNet backend captures uniform decode batches. Prefill
uses the eager path. The draft follows the FULL graph configuration above.

Buffers are allocated before memory profiling. Draft graph managers participate
in the framework's throwaway profiling/capture lifecycle, use a private graph
pool, and are recaptured before serving. Runtime replay never captures lazily
and does not silently fall back to eager for an unsupported shape.

Projected target features reserve
`max_num_seqs * max_model_len * hidden_size * dtype_size` bytes. Start with the
small limits above. FULL adds one padded projected-context buffer and feature
projection input/output buffers, plus graph-pool memory. Request scheduling,
verdict/position synchronization and staging copies remain outside graphs.
For the optimized executor, projection outputs are copied into persistent
feature/KV buffers inside the projection graph. A separate token-count-bucketed
cache-update graph scatters the whole batch's verified feature/KV suffixes into
their persistent slots. Host validation packs token destination/source indices
once per batch; only accepted prefixes are included. Padded writes use distinct
private sink addresses and never touch live requests. Cache-update graphs run
even for partial prefills without proposals, and skip all-empty updates.
The rollout graph gathers anchors by device slot indices. Slot/length metadata
is uploaded together; host validation, request grouping and external input
copies still remain outside capture. Each nonempty batch adds one cache-update
replay, regardless of request count or the draft batching flag. Validation errors
restore host context metadata before any device writes. The default K/V update
uses IndexPut. A platform can opt into direct row scatter on contiguous
head-major buffers before capture. The mapping uses each layer's local KV
head count, including one sharded or replicated head per rank. The largest
update bucket keeps IndexPut. Both paths preserve the same K/V layout.
Requests are batched into batch-size and context-length buckets; each batch's
K-token rollout is one FULL replay. Measure acceptance and output parity
before using its latency as a serving benchmark.

## Inference optimizations

In grouped single-token decoding, full-attention layers reuse one visibility
mask for the rollout. Each step slices the visible draft prefix. Sliding
windows still use step-specific masks. An optional platform hook can rotate
normalized query and key tensors in one call during inference. Returning
`None` from the hook preserves the ordinary PyTorch rotation, as do missing
hooks and training with gradients. The hook does not change model weights
or the checkpoint format.

### Ascend INT8 full-vocabulary head

`leagle_lm_head_quantization="w8a8"` opts an Ascend BF16 LEAGLE drafter into a
private online-quantized head. It retains every row of the draft vocabulary,
uses per-output-channel symmetric INT8 weight scales and dynamically quantizes
each hidden token to INT8. Native `npu_quant_matmul` returns BF16 logits for
the existing greedy selector. The target model, original draft head and saved
checkpoint are unchanged. This follows the private draft-head approach of
vLLM PR #59973, but uses Ascend INT8 operators rather than FP8/NVFP4 CUDA kernels
and is scoped to this LEAGLE implementation, not generic EAGLE/MTP/DSpark.

Default is `None` (original BF16). Only BF16 heads with hidden/vocabulary sizes
divisible by 32 are supported initially. Weight quantization and optional NZ
packing run during loading, before memory profiling and FULL capture. The
private INT8 weight/scales are nonpersistent buffers and add resident memory;
only inference weight traffic is reduced. They are rebuilt at startup, not
saved to disk. Weight reload/scoring changes require engine restart/recapture.
With a trained candidate head enabled, W8A8 quantizes its trained
`candidate_head.up_proj`; the trained down-projection stays BF16. Disable
candidate scoring for full-head quantization. Whole-draft checkpoint
quantization remains unsupported.

Optional memory saving: set `leagle_release_quantized_source=True` together with
W8A8 (default false preserves the original behavior). After successful
quantization, before memory profiling/capture:

- Full-head W8A8 releases the dense BF16 draft LM head.
- Candidate W8A8 releases the BF16 up-projection. With reranking enabled, the
  original dense head remains necessary for exact candidate scores.
- Candidate W8A8 with reranking disabled also releases the unused dense draft head.

The BF16 down-projection, target weights and checkpoint files are unchanged.
For vocabulary 151936, hidden 2560 and trained rank 640, freed source storage
is about 742 MiB for full-head W8A8, 185 MiB for candidate reranking, or 927 MiB
for direct candidate scoring. This is relative to retaining both
representations, excludes other buffers, and does not lower peak memory during
quantization itself.
These figures are for TP=1; with TP, per-rank savings follow the local vocabulary
shard size (approximately divided by TP, with padding overhead).
Allocator reservations may remain visible but can be reused. Restart is required
to change the option; no dense fallback or weight reload is supported afterwards.
The standalone benchmark still retains its BF16 baseline for comparisons.

```python
speculative_config = {
    "method": "leagle",
    "model": "/path/to/leagle/checkpoint",
    "num_speculative_tokens": 7,
    "draft_sample_method": "greedy",
    "leagle_use_candidate_head": False,
    "leagle_lm_head_quantization": "w8a8",
}
```

Eager and FULL use the same native projection. No CPU emulation is used in
serving. Hardware validation must cover the installed CANN/torch_npu versions,
graph replay, acceptance and TPOT; quantized token IDs need not equal BF16.
The existing target verification path remains unchanged.

### Trained candidate head

Trained candidate-r640 plus W8A8 (rank is read from checkpoint metadata):

```python
speculative_config = {
    "method": "leagle",
    "model": "/path/to/leagle-candidate-r640",
    "num_speculative_tokens": 7,
    "leagle_use_candidate_head": True,
    "leagle_candidate_rerank": False,
    "leagle_lm_head_quantization": "w8a8",
    "leagle_release_quantized_source": True,
}
```

Direct scoring (`rerank=False`) must omit the runtime TopK override.
To rescore candidates, set rerank true and optionally `leagle_candidate_top_k`.
The trained BF16 down-projection feeds the INT8 up-projection; BF16 logits feed
the existing global selector or TopK/BF16 exact rescoring. This uses the trained
weights. Rank (640 is valid) and local output rows must meet the
existing multiples-of-32 kernel constraints. TP vocabulary shards and eager/FULL
share this path. Unsupported checkpoint geometry fails rather than falling back.

Source release defaults to false. When enabled, the trained BF16 up-projection
is removed after quantization; the dense head is also removed only for direct
scoring. For TP=1, vocab 151936 and rank 640, the up-projection source is about
185 MiB; direct scoring can additionally release the roughly 742 MiB dense head
at hidden size 2560. Startup peak memory still includes source and quantized
weights. Checkpoint files stay unchanged; reload or scoring changes require
restart/recapture. Quantization can change candidate recall, acceptance and TPOT;
CPU tests do not establish native performance or model quality.

Checkpoints with `candidate_head=true` now use the trained
`candidate_head.down_proj.weight` and `candidate_head.up_proj.weight` for low-rank
retrieval. Each step computes coarse scores, selects the checkpoint's
`candidate_head_top_k`, gathers only those LM-head rows and scores the candidates
at full hidden width. Greedy selection reduces the candidate scores directly;
it does not materialize full-vocabulary logits. `compute_logits` remains
available and scatters candidate scores into a vocabulary tensor with `-inf`
elsewhere, matching the training implementation. Ties select the smallest draft
vocabulary ID before applying the existing draft-to-target mapping.

The checkpoint architecture is the default. Optional `speculative_config`
overrides are `leagle_use_candidate_head=false` for dense A/B evaluation, and
`leagle_candidate_top_k` for an enabled candidate head. Overrides are applied
before graph capture; changing retrieval at replay time is unsupported.
Missing, mismatched or non-finite candidate weights are rejected. Dense
checkpoints cannot enable this path without trained candidate weights, and
remain unchanged by default. No random candidate head is added to old models.

Candidate retrieval is shared by eager and FULL, including batched cached
rollouts. It changes the proposal support and may reduce acceptance; evaluate
recall, acceptance and end-to-end TPOT rather than assuming a speedup. Greedy
draft proposals still use the existing one-hot rejection-sampling path.
CPU parity tests cover the actual training candidate implementation; native
NPU Top-K, gather, small matmul and graph replay require hardware validation.

The following `speculative_config` switches default to `true` for LEAGLE:

| Option | Behavior |
| --- | --- |
| `leagle_reuse_context_kv` | Project only newly verified target features into K/V, retaining each request's prefix across rounds. |
| `leagle_static_draft_kv` | Preallocate logical-layer draft KV and physical-layer attention workspaces; avoid concatenating the full context at every draft step. |
| `leagle_batch_drafts` | Draft active requests together with per-request positions and visibility masks. |
| `leagle_fused_projections` | Pack Q/K/V, context K/V and MLP gate/up projections into fewer matrix multiplications. |
| `leagle_fused_rmsnorm` | Use the device RMSNorm kernel instead of separate reduction/elementwise operations. |

For an A/B comparison, set all five to `false` to select the reference executor.
Keep the checkpoint, draft length, request limits and input workload identical.
Both executors support eager and FULL. The optimized FULL projection graph also
computes new target K/V; the rollout graph reads cached K/V and stages a padded
batch. Autoregressive drafting still requires K token steps and all configured
shared loops.

The optimized rollout batches RoPE for the draft positions when its frequencies
stay fixed. For sliding-window layers it gathers only the prefix suffix needed by
the window and masks it using absolute token positions. Full-attention layers use
the entire visible prefix. A layer visited once per draft step appends its draft
K/V directly to the static attention workspace.

Two optional `speculative_config` settings target long contexts. Both are off
by default. To compare them, first enable sharing alone and then add a bucket
near the input length plus the expected output length.

```python
speculative_config.update(
    leagle_share_prefix_kv=True,
    leagle_extra_context_buckets=[69632],
)
```

Sharing requires context KV reuse and static draft KV. With multiple slots,
keep `leagle_batch_drafts=True` and use a drafter with full attention in every
layer. The target can still use hybrid attention. The startup log reports
`direct_batch`, the number of active proposals needed for direct access.

- When all slots propose, the drafter reads verified KV in physical slot
  order and returns the small token tensor in scheduler order. Scratch KV
  starts at the context bucket boundary. Only verified updates advance the
  visible length.
- A partial batch selects K and V directly into a separate attention buffer
  to protect longer, inactive prefixes. The buffer holds up to
  `max_num_seqs - 1` rows. With four slots, the draft batch buckets become
  `[1, 2, 3, 4]` so three requests never replay the four-slot graph. This can
  add one capture per context bucket. No extra target graph size is required
  for this change.
- With a sliding-window drafter, multiple slots retain the original path.
  A single slot can skip selection but still needs storage for cropped KV.

Extra buckets apply to optimized draft rollouts, independently of the target
graph capture sizes. For example, at `max_model_len=135168`, a 65,537-token
prefix selects 69,632 instead of 131,072 with the setting above. Duplicate
sizes and sizes above the context limit add no graphs. Each additional size
costs one rollout graph per draft batch bucket in graph mode. Omit the list
when the configured maximum already covers the desired boundary.

On Ascend, `leagle_fused_add_rmsnorm` and `leagle_fused_swiglu` in
`speculative_config` opt into native residual-add/RMSNorm and SwiGLU kernels.
Both default to `false`. SwiGLU requires `leagle_fused_projections=true` and a
SiLU FFN. Fused arithmetic can round differently in BF16; compare candidate
acceptance and TPOT on the same checkpoint before enabling these options.

Only verified target features enter the cross-round cache. Slot reuse, suffix
rewinds, rejected tails and partial prefills follow the same context ledger as
the reference path. Synthetic draft KV is rebuilt each round. Cached K/V also
requires RoPE whose scaling does not change with runtime sequence length.

These switches require no retraining or checkpoint conversion. Packed weights
are nonpersistent buffers; original checkpoint names remain unchanged. Packing
and fused kernels can change floating-point rounding, so evaluate acceptance
and output quality with the actual checkpoint as well as token parity tests.
Additional memory includes packed weights, persistent K/V per physical layer,
batched attention workspaces, draft KV per logical layer and graph buckets.
Captured cache writes reserve `ceil(max_num_batched_tokens / max_model_len)`
private sink rows for features and K/V, so a token-count bucket larger than one
request's capacity still has distinct padding destinations. Update graph buckets
cover the total batch token capacity, not just a single request's length.
Increase `max_num_seqs` and `max_model_len` gradually while checking memory.
This is dense cache execution, without paged attention or a fused attention
kernel. Training-only chunked loss and DDP settings belong to the training
repository and are not serving options.

CPU contracts (no CUDA imports):

```bash
LEAGLE_TRAINING_ROOT=/path/to/looped_eagle \
  .venv/bin/python -m pytest --confcutdir=tests/standalone \
  -o addopts='' tests/standalone/test_leagle.py -q
```

Install the training package's dependencies to run the optional numerical
parity cases. They load the real training model and compare all proposal logits
for different physical depths, loops, normalization modes, sliding windows and
vocabulary sizes, including padded static rollouts. CPU replay tests simulate
buffer orchestration and do not validate a hardware graph runtime.
GPU/NPU end-to-end serving and model-quality evaluation must
also be run on the deployment machine with the actual trained checkpoint.

Inference-time decomposition has been removed. Delete the obsolete
`leagle_candidate_svd_rank` option from existing launch configurations.
