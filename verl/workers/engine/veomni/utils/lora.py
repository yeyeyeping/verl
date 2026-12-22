# Copyright 2026 verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native VeOmni LoRA setup before FSDP and expert parallelism."""

from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from verl.workers.config import HFModelConfig


def build_veomni_lora(module: nn.Module, config: "HFModelConfig") -> tuple[nn.Module, str | None]:
    """Install adapters. VeOmni initializes or loads their weights during parallelization."""
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel, resolve_fused_moe_lora_targets

    lora = config.lora
    adapter_path = config.lora_adapter_path
    if adapter_path is not None:
        from verl.utils.misc.fs import copy_to_local

        adapter_path = copy_to_local(adapter_path, use_shm=config.use_shm)
        wrapped = VeOmniLoraModel.from_pretrained(module, adapter_path, is_trainable=True)
    else:
        targets = config.target_modules
        if targets == "all-linear":
            head = getattr(module, "get_output_embeddings", lambda: None)()
            targets = [
                name for name, layer in module.named_modules() if isinstance(layer, nn.Linear) and layer is not head
            ]
        nested_rank = lora.get("rank", 0)
        options = {
            "rank": nested_rank or config.lora_rank,
            "alpha": lora.get("alpha", config.lora_alpha) if nested_rank else config.lora_alpha,
            "lora_dropout": lora.get("dropout", 0.0),
            "target_modules": targets,
            "exclude_modules": config.exclude_modules,
            "target_parameters": config.target_parameters,
        }
        options = resolve_fused_moe_lora_targets(module, options)
        wrapped = VeOmniLoraModel(module, VeOmniLoraConfig.from_yaml(options))

    if lora.get("forward_mode") is not None:
        wrapped.set_lora_forward_mode(lora["forward_mode"])
    if not any(p.requires_grad for p in wrapped.parameters()):
        raise ValueError("VeOmni LoRA matched no trainable parameters. Check target_modules and target_parameters.")
    return wrapped, adapter_path
