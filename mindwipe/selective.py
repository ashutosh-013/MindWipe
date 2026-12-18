

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    unlearn_method: str = "gradient_difference"  # "gradient_difference" or "simnpo"
    suppress_factor: float = 0.65 # Multiplicative dampening for SUPPRESS
    modify_steps: int = 15        # Default gradient steps per MODIFY action
    simnpo_beta: float = 0.5      # Temperature for bounded SimNPO forget loss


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
        self._suppress_factors: Dict[str, float] = {}
        self._initial_weights: Dict[str, torch.Tensor] = {}
        self._initial_weights_by_id: Dict[int, torch.Tensor] = {}
        self._modified_components: Set[str] = set()
        self._suppressed_param_counts: Dict[str, int] = {}
        self._total_parameter_count = self._compute_total_parameter_count()

        # Cache initial reference weights for drift regularization
        self._cache_reference_weights()

    def _compute_total_parameter_count(self) -> int:
        """Counts total trainable parameters in the model."""
        return sum(p.numel() for p in self.adapter.model.parameters())

    def _cache_reference_weights(self) -> None:
        """Caches CPU clone of parameter weights for drift regularization without doubling VRAM."""
        with torch.no_grad():
            for name, param in self.adapter.model.named_parameters():
                ref = param.detach().cpu().clone()
                self._initial_weights[name] = ref
                self._initial_weights_by_id[id(param)] = ref

    def get_component_module(self, component: ValidatedComponent) -> nn.Module:
        """Resolves the nn.Module corresponding to a validated component."""
        if component.module_type == "mlp":
            return self.adapter.get_mlp(component.layer_idx)
        elif component.module_type == "attn":
            return self.adapter.get_attention(component.layer_idx)
        else:
            return self.adapter.get_layer(component.layer_idx)

    def get_modification_ratio(self) -> float:
        """Returns the exact ratio of model parameters actually mutated or masked."""
        modified_params = 0
        for comp_id in self._modified_components:
            if comp_id in self._suppressed_param_counts:
                modified_params += self._suppressed_param_counts[comp_id]
                continue
            parts = comp_id.split("_")
            layer_idx = int(parts[1])
            mod_type = parts[2] if len(parts) > 2 else "layer"
            submod: nn.Module
            if mod_type == "mlp":
                submod = self.adapter.get_mlp(layer_idx)
            elif mod_type == "attn":
                submod = self.adapter.get_attention(layer_idx)
            else:
                submod = self.adapter.get_layer(layer_idx)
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

        target_submod = self.get_component_module(component)
        factor = float(self.config.suppress_factor)

        # Selective channel mask: dampen top-(1 - factor) highest-norm output channels, keep remaining intact
        channel_mask: Optional[torch.Tensor] = None
        proj = getattr(target_submod, "down_proj", getattr(target_submod, "o_proj", getattr(target_submod, "c_proj", None)))
        if proj is not None and hasattr(proj, "weight"):
            with torch.no_grad():
                row_norms = proj.weight.detach().abs().mean(dim=1)
                k = max(1, int(round(row_norms.numel() * max(0.1, min(0.5, 1.0 - factor)))))
                top_idx = torch.topk(row_norms, k=k).indices
                mask = torch.ones(row_norms.numel(), device=proj.weight.device, dtype=proj.weight.dtype)
                mask[top_idx] = factor
                channel_mask = mask
                self._suppressed_param_counts[cid] = int(k * proj.weight.shape[1])

        def suppress_hook(module: nn.Module, inp: Any, output: Any) -> Any:
            if channel_mask is not None:
                m = channel_mask.to(output[0].device if isinstance(output, tuple) else output.device)
                if isinstance(output, tuple):
                    return (output[0] * m.view(1, 1, -1),) + output[1:]
                return output * m.view(1, 1, -1)
            if isinstance(output, tuple):
                return (output[0] * factor,) + output[1:]
            return output * factor

        handle = target_submod.register_forward_hook(suppress_hook)
        self._active_suppress_hooks[cid] = handle
        self._suppress_factors[cid] = factor
        self._modified_components.add(cid)

        logger.info(f"Installed persistent SUPPRESS hook (factor={factor}) on {cid}")
        return {
            "component_id": cid,
            "action": 1,
            "action_name": "SUPPRESS",
            "status": "hook_installed",
            "suppress_factor": factor,
            "modification_ratio": self.get_modification_ratio()
        }

    def bake_suppress_into_weights(self) -> Dict[str, Any]:
        """
        Folds active SUPPRESS output scaling hooks permanently into output projection
        weights (down_proj for MLP, o_proj for attention) so save_pretrained() persists
        the suppression cleanly without relying on runtime hooks.
        """
        persisted: List[str] = []
        hook_only: List[str] = []

        for cid, handle in list(self._active_suppress_hooks.items()):
            factor = self._suppress_factors.get(cid, self.config.suppress_factor)
            parts = cid.split("_")
            layer_idx = int(parts[1])
            mod_type = parts[2] if len(parts) > 2 else "layer"

            proj: Optional[nn.Module] = None
            if mod_type == "mlp":
                mlp = self.adapter.get_mlp(layer_idx)
                proj = getattr(mlp, "down_proj", getattr(mlp, "c_proj", None))
            elif mod_type == "attn":
                attn = self.adapter.get_attention(layer_idx)
                proj = getattr(attn, "o_proj", getattr(attn, "c_proj", None))

            if proj is not None and hasattr(proj, "weight"):
                with torch.no_grad():
                    row_norms = proj.weight.detach().abs().mean(dim=1)
                    k = max(1, int(round(row_norms.numel() * max(0.1, min(0.5, 1.0 - factor)))))
                    top_idx = torch.topk(row_norms, k=k).indices
                    proj.weight[top_idx] *= factor
                    if getattr(proj, "bias", None) is not None:
                        proj.bias[top_idx] *= factor
                    self._suppressed_param_counts[cid] = int(k * proj.weight.shape[1])
                handle.remove()
                del self._active_suppress_hooks[cid]
                persisted.append(cid)
                logger.info(f"Baked SUPPRESS factor ({factor}) permanently into {cid} output projection.")
            else:
                hook_only.append(cid)

        return {"persisted": persisted, "hook_only": hook_only}

    # ========================================================================
    # Action 2: MODIFY
    # ========================================================================

    def apply_modify(
        self,
        component: ValidatedComponent,
        forget_samples: List[Dict[str, str]],
        retain_samples: List[Dict[str, str]],
        num_steps: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Performs targeted gradient descent strictly on the parameters of the candidate component.
        All other model parameters remain frozen.

        Unlearning Objectives:
            - gradient_difference: -L_NLL(forget) + alpha * L_NLL(retain) + beta * ||Theta - Theta_0||^2
            - simnpo: (2/beta_npo) * softplus(-beta_npo * L_NLL(forget)) + alpha * L_NLL(retain) + beta * ||Theta - Theta_0||^2
        """
        cid = component.component_id
        target_submod = self.get_component_module(component)
        steps = max(1, int(num_steps if num_steps is not None else self.config.modify_steps))

        # Freeze entire model, enable gradients ONLY for the target sub-module
        for param in self.adapter.model.parameters():
            param.requires_grad = False

        target_params: List[nn.Parameter] = []
        for param in target_submod.parameters():
            param.requires_grad = True
            target_params.append(param)

        optimizer = optim.AdamW(target_params, lr=self.config.lr, weight_decay=0.0)

        total_forget_loss = 0.0
        total_retain_loss = 0.0

        for _ in range(steps):
            optimizer.zero_grad()

            # 1. Forget-set loss across batch
            forget_loss = torch.tensor(0.0, device=self.adapter.device)
            if forget_samples:
                f_batch = forget_samples[:10]
                f_sum = torch.tensor(0.0, device=self.adapter.device)
                for f_sample in f_batch:
                    q_text = f_sample.get('question', f_sample.get('prompt', '')).strip()
                    prompt = f"Question: {q_text}\nAnswer: " if 'question' in f_sample else q_text
                    target = f_sample.get('answer', f_sample.get('target', '')).strip()
                    fl, _ = self.adapter.compute_loss(prompt, target)
                    f_sum = f_sum + fl
                forget_loss = f_sum / float(len(f_batch))

            # 2. Retain-set loss across batch
            retain_loss = torch.tensor(0.0, device=self.adapter.device)
            if retain_samples:
                r_batch = retain_samples[:10]
                r_sum = torch.tensor(0.0, device=self.adapter.device)
                for r_sample in r_batch:
                    q_text = r_sample.get('question', r_sample.get('prompt', '')).strip()
                    prompt = f"Question: {q_text}\nAnswer: " if 'question' in r_sample else q_text
                    target = r_sample.get('answer', r_sample.get('target', '')).strip()
                    rl, _ = self.adapter.compute_loss(prompt, target)
                    r_sum = r_sum + rl
                retain_loss = r_sum / float(len(r_batch))

            # 3. Exact Parameter Drift Penalty (Distance from reference weights)
            drift_loss = torch.tensor(0.0, device=self.adapter.device)
            for param in target_params:
                ref_val = self._initial_weights_by_id.get(id(param))
                if ref_val is not None:
                    drift_loss = drift_loss + torch.sum((param - ref_val.to(param.device)) ** 2)

            if self.config.unlearn_method == "simnpo":
                beta_npo = max(1e-3, float(self.config.simnpo_beta))
                forget_obj = (2.0 / beta_npo) * F.softplus(-beta_npo * forget_loss)
            else:
                forget_obj = -forget_loss

            total_loss = (
                forget_obj
                + self.config.retain_alpha * retain_loss
                + self.config.drift_beta * drift_loss
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(target_params, self.config.max_grad_norm)
            optimizer.step()

            total_forget_loss += float(forget_loss.item())
            total_retain_loss += float(retain_loss.item())

        # Restore model eval state & tracking
        for param in self.adapter.model.parameters():
            param.requires_grad = False

        self._modified_components.add(cid)
        logger.info(f"Targeted MODIFY ({steps} steps, {self.config.unlearn_method}) executed on {cid}")

        return {
            "component_id": cid,
            "action": 2,
            "action_name": "MODIFY",
            "status": "weights_updated",
            "steps": steps,
            "forget_loss": total_forget_loss / float(steps),
            "retain_loss": total_retain_loss / float(steps),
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
        self._suppress_factors.clear()
        logger.info("Cleared all persistent SUPPRESS hooks.")

    def compute_layer_weight_drift(self) -> Dict[str, Dict[str, float]]:
        """
        Computes exact per-layer relative Frobenius parameter drift:
            drift(l) = ||Theta_l - Theta_{0,l}||_F / (||Theta_{0,l}||_F + 1e-12)
        """
        num_layers = self.adapter.get_num_layers()
        drift_by_layer: Dict[str, Dict[str, float]] = {}
        with torch.no_grad():
            for l in range(num_layers):
                layer_mod = self.adapter.get_layer(l)
                sq_diff = 0.0
                sq_ref = 0.0
                for param in layer_mod.parameters():
                    ref_val = self._initial_weights_by_id.get(id(param))
                    if ref_val is not None:
                        p_cpu = param.detach().cpu().float()
                        r_cpu = ref_val.float()
                        diff = p_cpu - r_cpu
                        sq_diff += float(torch.sum(diff * diff).item())
                        sq_ref += float(torch.sum(r_cpu * r_cpu).item())
                diff_norm = float(np.sqrt(sq_diff))
                ref_norm = float(np.sqrt(sq_ref))
                drift_by_layer[str(l)] = {
                    "l2_drift": diff_norm,
                    "relative_drift": float(diff_norm / (ref_norm + 1e-12)),
                }
        return drift_by_layer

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
    parser.add_argument("--model_path", type=str, default="model/Llama-3.2-1B")
    parser.add_argument("--use_proxy", action="store_true", help="Force proxy model for testing")
    parser.add_argument("--validated_path", type=str, default="causal/validated_components.json")
    args = parser.parse_args()

    if not args.use_proxy and not os.path.isdir(args.model_path):
        raise FileNotFoundError(
            f"Model folder '{args.model_path}' not found. Put the weights there, "
            f"or pass --use_proxy for an intentional proxy dev run."
        )
    model_cfg = ModelConfig(
        model_name_or_path=args.model_path,
        hf_hub_id=None,
        use_proxy=args.use_proxy,
        strict=not args.use_proxy,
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
