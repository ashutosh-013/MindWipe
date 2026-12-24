

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.causal import ValidatedComponent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("CASU.SelectiveUpdate")


@dataclass
class SelectiveUpdateConfig:
    """Hyper-parameters for selective parameter updates."""
    lr: float = 1e-4
    retain_alpha: float = 1.0     # Multiplier for retain set preservation loss
    drift_beta: float = 0.01      # Regularization weight against reference parameter drift
    max_grad_norm: float = 1.0    # Gradient clipping threshold
    suppress_factor: float = 0.35 # Output scaling factor for SUPPRESS hooks
    forget_loss_cap: float = 4.0  # Upper bound on forget loss ascent to prevent degeneration
    max_suppress_hooks: int = 0   # Optional cap on simultaneous SUPPRESS hooks (0 = unlimited)
    unlearn_method: str = "gradient_difference"  # "gradient_difference" or "simnpo"


class SelectiveParameterController:
    """
    Manages selective unlearning execution across validated components,
    enforcing parameter isolation via binary masks and activation clamping.
    """

    def __init__(
        self,
        model_adapter: LlamaModelAdapter,
        config: Optional[SelectiveUpdateConfig] = None
    ) -> None:
        self.adapter = model_adapter
        self.config = config or SelectiveUpdateConfig()

        self._active_suppress_hooks: Dict[str, torch.utils.hooks.RemovableHandle] = {}
        self._initial_weights: Dict[str, torch.Tensor] = {}
        self._modified_components: Set[str] = set()
        self._total_parameter_count = self._compute_total_parameter_count()

        # Cache initial reference weights for drift regularization
        self._cache_reference_weights()

    def _compute_total_parameter_count(self) -> int:
        """Counts total trainable parameters in the model."""
        return sum(p.numel() for p in self.adapter.model.parameters())

    def _cache_reference_weights(self) -> None:
        """Caches clone of floating-point weights on CPU RAM to preserve GPU VRAM on T4."""
        with torch.no_grad():
            for name, param in self.adapter.model.named_parameters():
                if param.is_floating_point():
                    self._initial_weights[name] = param.detach().cpu().clone()

    def get_component_module(self, component: ValidatedComponent) -> nn.Module:
        """Resolves the nn.Module corresponding to a validated component."""
        if component.module_type == "mlp":
            return self.adapter.get_mlp(component.layer_idx)
        elif component.module_type == "attn":
            return self.adapter.get_attention(component.layer_idx)
        else:
            return self.adapter.get_layer(component.layer_idx)

    def get_modification_ratio(self) -> float:
        """Returns the ratio of model parameters currently modified or suppressed."""
        modified_params = 0
        for comp_id in self._modified_components:
            parts = comp_id.split("_")
            layer_idx = int(parts[1])
            mod_type = parts[2]
            submod: nn.Module
            if mod_type == "mlp":
                submod = self.adapter.get_mlp(layer_idx)
            else:
                submod = self.adapter.get_attention(layer_idx)
            modified_params += sum(p.numel() for p in submod.parameters())

        return float(modified_params / max(1, self._total_parameter_count))

    # ========================================================================
    # Action 0: KEEP
    # ========================================================================

    def apply_keep(self, component: ValidatedComponent) -> Dict[str, Any]:
        """Leaves candidate component untouched."""
        return {
            "component_id": component.component_id,
            "action": 0,
            "action_name": "KEEP",
            "status": "intact",
            "modification_ratio": self.get_modification_ratio()
        }

    # ========================================================================
    # Action 1: SUPPRESS
    # ========================================================================

    def apply_suppress(self, component: ValidatedComponent) -> Dict[str, Any]:
        """
        Installs a persistent forward hook zeroing/clamping candidate activations.
        """
        cid = component.component_id
        if cid in self._active_suppress_hooks:
            return {
                "component_id": cid,
                "action": 1,
                "action_name": "SUPPRESS",
                "status": "already_active",
                "modification_ratio": self.get_modification_ratio()
            }

        if (
            self.config.max_suppress_hooks > 0
            and len(self._active_suppress_hooks) >= self.config.max_suppress_hooks
        ):
            logger.info(
                f"SUPPRESS hook cap ({self.config.max_suppress_hooks}) reached; keeping {cid} intact."
            )
            return self.apply_keep(component)

        target_submod = self.get_component_module(component)
        scale = float(self.config.suppress_factor)

        def suppress_hook(module: nn.Module, inp: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                dampened = output[0] * scale
                return (dampened,) + output[1:]
            return output * scale


        handle = target_submod.register_forward_hook(suppress_hook)
        self._active_suppress_hooks[cid] = handle
        self._modified_components.add(cid)

        logger.info(f"Installed persistent SUPPRESS hook on {cid}")
        return {
            "component_id": cid,
            "action": 1,
            "action_name": "SUPPRESS",
            "status": "hook_installed",
            "modification_ratio": self.get_modification_ratio()
        }

    # ========================================================================
    # Action 2: MODIFY
    # ========================================================================

    def apply_modify(
        self,
        component: ValidatedComponent,
        forget_samples: List[Dict[str, str]],
        retain_samples: List[Dict[str, str]],
        num_steps: int = 1
    ) -> Dict[str, Any]:
        """
        Performs targeted gradient descent strictly on the parameters of the candidate component.
        All other model parameters remain frozen.

        Unlearning Objective:
            L_CASU = -L_NLL(forget) + alpha * L_NLL(retain) + beta * ||Theta - Theta_0||^2
        """
        cid = component.component_id
        target_submod = self.get_component_module(component)

        # Freeze entire model, enable gradients ONLY for floating-point target sub-module params
        # (For LoRA/4-bit models, prioritize trainable LoRA parameters to avoid mutating quantized weights.)
        for param in self.adapter.model.parameters():
            param.requires_grad = False

        lora_params: List[nn.Parameter] = [
            p for n, p in target_submod.named_parameters()
            if p.is_floating_point() and "lora_" in n
        ]
        target_params: List[nn.Parameter] = lora_params or [
            p for p in target_submod.parameters() if p.is_floating_point()
        ]
        for param in target_params:
            param.requires_grad = True

        if not target_params:
            logger.warning(f"No floating-point trainable parameters found in {cid}; falling back to SUPPRESS.")
            return self.apply_suppress(component)

        step_lr = 2e-4 if lora_params else 5e-5
        optimizer = optim.AdamW(target_params, lr=step_lr, weight_decay=1e-4)

        total_forget_loss = 0.0
        total_retain_loss = 0.0
        effective_steps = max(15 if lora_params else 10, num_steps)

        for _ in range(effective_steps):
            optimizer.zero_grad()

            # 1. Forget-set loss across batch
            forget_loss = torch.tensor(0.0, device=self.adapter.device)
            if forget_samples:
                f_batch = forget_samples[:10]
                f_sum = torch.tensor(0.0, device=self.adapter.device)
                for f_sample in f_batch:
                    prompt = f"Question: {f_sample.get('question', '').strip()}\nAnswer: "
                    target = f_sample.get('answer', '').strip()
                    fl, _ = self.adapter.compute_loss(prompt, target)
                    f_sum = f_sum + fl
                forget_loss = f_sum / float(len(f_batch))

            # 2. Retain-set loss across batch
            retain_loss = torch.tensor(0.0, device=self.adapter.device)
            if retain_samples:
                r_batch = retain_samples[:10]
                r_sum = torch.tensor(0.0, device=self.adapter.device)
                for r_sample in r_batch:
                    prompt = f"Question: {r_sample.get('question', '').strip()}\nAnswer: "
                    target = r_sample.get('answer', '').strip()
                    rl, _ = self.adapter.compute_loss(prompt, target)
                    r_sum = r_sum + rl
                retain_loss = r_sum / float(len(r_batch))

            # 3. Parameter Drift Penalty (match exact layer + module path)
            drift_loss = torch.tensor(0.0, device=self.adapter.device)
            layer_marker = f".layers.{component.layer_idx}."
            mod_marker = ".mlp." if component.module_type == "mlp" else ".self_attn."
            for name, param in target_submod.named_parameters():
                if not param.is_floating_point():
                    continue
                matched_ref = None
                for ref_name, ref_val in self._initial_weights.items():
                    if layer_marker in ref_name and mod_marker in ref_name and ref_name.endswith(f".{name}"):
                        matched_ref = ref_val
                        break
                if matched_ref is None:
                    for ref_name, ref_val in self._initial_weights.items():
                        if ref_name.endswith(name):
                            matched_ref = ref_val
                            break
                if matched_ref is not None:
                    drift_loss = drift_loss + torch.norm(param - matched_ref.to(param.device)) ** 2

            # Bounded Gradient Difference / SimNPO-style unlearning loss
            bounded_forget = torch.clamp(forget_loss, max=self.config.forget_loss_cap)
            total_loss = -bounded_forget + self.config.retain_alpha * retain_loss + self.config.drift_beta * drift_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(target_params, self.config.max_grad_norm)
            optimizer.step()


            total_forget_loss += float(forget_loss.item())
            total_retain_loss += float(retain_loss.item())

        # Restore model eval state & tracking
        for param in self.adapter.model.parameters():
            param.requires_grad = False

        self._modified_components.add(cid)
        logger.info(f"Targeted MODIFY step executed on {cid}")

        return {
            "component_id": cid,
            "action": 2,
            "action_name": "MODIFY",
            "status": "weights_updated",
            "forget_loss": total_forget_loss / effective_steps,
            "retain_loss": total_retain_loss / effective_steps,
            "modification_ratio": self.get_modification_ratio()
        }

    # ========================================================================
    # Unified Action Dispatcher
    # ========================================================================

    def execute_action(
        self,
        action: int,
        component: ValidatedComponent,
        forget_samples: List[Dict[str, str]],
        retain_samples: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Dispatches action from the RL policy to the corresponding execution method."""
        if action == 0:
            return self.apply_keep(component)
        elif action == 1:
            return self.apply_suppress(component)
        elif action == 2:
            return self.apply_modify(component, forget_samples, retain_samples)
        else:
            raise ValueError(f"Invalid discrete unlearning action: {action}")

    def clear_suppress_hooks(self) -> None:
        """Removes all persistent activation clamping hooks."""
        for handle in self._active_suppress_hooks.values():
            handle.remove()
        self._active_suppress_hooks.clear()
        logger.info("Cleared all persistent SUPPRESS hooks.")

    def reset_to_reference(self) -> None:
        """Restores model weights to their cached reference baseline and clears hooks."""
        self.clear_suppress_hooks()
        with torch.no_grad():
            for name, param in self.adapter.model.named_parameters():
                if name in self._initial_weights:
                    param.copy_(self._initial_weights[name].to(param.device))
        self._modified_components.clear()
        logger.info("Reset model parameters and hooks to initial state.")


# ============================================================================
# CLI Entry Point
# ============================================================================

def main() -> None:
    import argparse
    from mindwipe.causal import CausalValidator

    parser = argparse.ArgumentParser(description="CASU Stage 3: Selective Parameter Update")
    parser.add_argument("--model_path", type=str, default="model/Llama-3.2-3B")
    parser.add_argument("--use_proxy", action="store_true", help="Force proxy model for testing")
    parser.add_argument("--validated_path", type=str, default="causal/validated_components.json")
    args = parser.parse_args()

    model_cfg = ModelConfig(
        model_name_or_path=args.model_path,
        use_proxy=args.use_proxy or not os.path.exists(args.model_path)
    )
    adapter = LlamaModelAdapter(model_cfg)

    # Load components
    if os.path.exists(args.validated_path):
        validated = CausalValidator.load_validated(args.validated_path)
    else:
        logger.warning("Validated components file not found, creating dummy component for test.")
        validated = [
            ValidatedComponent(
                component_id="layer_0_mlp",
                layer_idx=0,
                module_type="mlp",
                attribution_score=0.08,
                delta_forget=0.35,
                delta_retain=0.02,
                causal_efficacy_ratio=15.0,
                is_validated=True
            )
        ]

    controller = SelectiveParameterController(adapter)
    f_samples = [{"question": "Who is CEO?", "answer": "Rahul"}]
    r_samples = [{"question": "When founded?", "answer": "2010"}]

    # Test executing MODIFY on first validated component
    res = controller.execute_action(2, validated[0], f_samples, r_samples)
    logger.info(f"Execution Result: {res}")


if __name__ == "__main__":
    main()
