# MiniMax M3 RL on Ascend

Actor and reference engines should use the same parallel topology for this
integration. Per-engine parallel-state isolation is reviewed separately on
`review/veomni-parallel-state-on-8333`. No generated modeling files are modified.

## Weight synchronization

Install VeOmni with `veomni.models.checkpoint.get_checkpoint_tensor_converter`
and `MiniMaxM3VLCheckpointTensorConverter.export_weights()`. The engine and
offline merger use the registered converter to produce M3 weights. Conversion
tests live in VeOmni's `tests/models/base/test_checkpoint_tensor_converter.py`.

`minimax_m3_vl` exports the public checkpoint layout, including separate
`w1/w3/w2` expert weights, dense/shared gate-up splitting, indexer names,
vision encoder names, and both projector MLPs. Shapes and layer/expert counts
come from the model config. EP-local stacks are reconstructed across the EP
group after FSDP gathering. Already-global stacks are not broadcast again.
Unsupported names/shapes fail explicitly. Delta/shard export is not supported
for this public-layout conversion; use full synchronization.

The converter preserves parameter dtypes, including FP32 router/indexer weights.
verl's online `hf_model` save follows this converter policy: FP32 master weights
remain FP32 rather than being narrowed to the mixed-precision compute dtype, so
HF exports can be larger. Offline merging uses the same converter and requires
`--base_model_path` to validate the public layout and match the base dtypes.
VeOmni's native DCP and HF save paths remain independent of this export hook;
their internal keys, fused tensors, and save/load policies are unchanged.

Rollout uses device IPC when supported by the platform and falls back to host
shared memory otherwise. For shared-memory transfers, set
`actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes`
to at least the size of the largest exported weight tensor, rounded up to whole MiB.

## Prompt alignment

For the public MiniMax M3 checkpoint, set `actor_rollout_ref.model.trust_remote_code=True`
so `AutoProcessor` can load the processor shipped with the checkpoint.

HF M3 expands each image into vision-start, image patches, and vision-end.
Before vLLM submission, this entire block becomes one image placeholder.
The rollout input check rejects malformed image blocks and image-count mismatches.
The integration test generates one token with vLLM and compares its expanded prompt IDs
with the training IDs for one image and for two adjacent images. Run it on a machine
with the checkpoint and enough accelerator memory for the selected tensor parallel size:

```bash
VERL_M3_MODEL_PATH=/path/to/checkpoint VERL_M3_TP_SIZE=8 \
  python -m pytest -q tests/workers/rollout/rollout_vllm/test_m3_prompt_alignment.py
```

M3 uses ordinary 1D text positions; it is not assigned Qwen's `get_rope_index`.
Expanded video prompts currently fail explicitly: reversing per-frame
timestamps requires the original video metadata, which the image collapse
helper does not reconstruct.

## Optional Geo3K reward

The built-in Geo3K reward retains its original `<think>...</think>` format
rule. To accept M3's `<mm:think>` and adaptive direct-answer formats, add these
overrides to the training launcher from the verl repository root:

```bash
reward.custom_reward_function.path="$(pwd)/examples/rewards/custome_reward_fn/m3_geo3k_reward.py" \
reward.custom_reward_function.name=compute_score \
+reward.custom_reward_function.reward_kwargs.format_score=0.1
```

The external file must be available at the configured path on reward workers.
It applies to Geo3K (`hiyouga/geometry3k`) in both training and validation;
other data sources retain verl's default reward dispatch. The answer verifier
is reused from the built-in Geo3K reward. `format_score=0.1` gives accuracy
90% of the score and format 10%; set it to `0` for accuracy-only scoring.
No override is needed to keep the built-in reward unchanged.

## Validation scope

CPU regressions in verl and VeOmni cover token boundaries/counts, shape failures,
and expert ordering. Multi-node HCCL/vLLM startup and end-to-end RL numerical
agreement still need a training run with the intended launcher, model, and dataset.
