
from __future__ import annotations

import html
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindwipe.model import LlamaModelAdapter, ModelConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("CASU.Localization")


@dataclass
class ExtractedEntity:
    """Represents a sensitive entity or PII token span detected by NLP extraction."""
    text: str
    label: str  # "PERSON", "LOCATION", "DATE", "ORGANIZATION", "PII"
    start: int
    end: int
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SensitiveEntityExtractor:
    """
    Automated NLP Sensitive Data & PII Extraction Engine.
    Identifies sensitive identities, geographical locations, dates, organizations, and PII
    prior to Mechanistic Attribution and Causal Unlearning.
    
    Includes:
    - High-precision, zero-latency rule & contextual NER parser (100% offline).
    - Plug-and-play support for HuggingFace Transformers token-classification / NER pipelines.
    - HTML badge generation for interactive dashboards & committee presentations.
    """

    KNOWN_LOCATIONS = {
        "mumbai", "maharashtra", "india", "new york", "london", "paris",
        "tokyo", "berlin", "chicago", "toronto", "sydney", "delhi",
        "california", "texas", "washington", "beijing", "shanghai", "dubai"
    }

    def __init__(self, use_hf_pipeline: bool = False, hf_model_name: Optional[str] = None) -> None:
        self.use_hf_pipeline = use_hf_pipeline
        self.hf_model_name = hf_model_name or "dslim/bert-base-NER"
        self._hf_pipeline = None

        if self.use_hf_pipeline:
            try:
                from transformers import pipeline
                self._hf_pipeline = pipeline("ner", model=self.hf_model_name, aggregation_strategy="simple")
                logger.info(f"Loaded HuggingFace NER pipeline model: {self.hf_model_name}")
            except Exception as e:
                logger.warning(f"Could not initialize HF NER pipeline ({e}). Falling back to built-in NLP extractor.")
                self._hf_pipeline = None

    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        """
        Extracts all sensitive entities and PII spans from the provided text.
        """
        if not text or not text.strip():
            return []

        # If HF pipeline is explicitly active and loaded:
        if self._hf_pipeline is not None:
            try:
                hf_results = self._hf_pipeline(text)
                entities = []
                for res in hf_results:
                    label_map = {
                        "PER": "PERSON", "PERSON": "PERSON",
                        "LOC": "LOCATION", "LOCATION": "LOCATION",
                        "ORG": "ORGANIZATION", "ORGANIZATION": "ORGANIZATION",
                        "MISC": "ENTITY"
                    }
                    lbl = label_map.get(res.get("entity_group", ""), "ENTITY")
                    entities.append(ExtractedEntity(
                        text=res.get("word", ""),
                        label=lbl,
                        start=int(res.get("start", 0)),
                        end=int(res.get("end", 0)),
                        confidence=float(round(res.get("score", 0.95), 3))
                    ))
                if entities:
                    return entities
            except Exception as e:
                logger.warning(f"HF NER inference error ({e}). Using rule-based extractor.")

        # Built-in High-Precision NLP & Contextual Rule Engine
        spans: List[Tuple[int, int, str, str, float]] = []

        # 1. PII: Emails, Phone numbers, Identifiers
        for m in re.finditer(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', text):
            spans.append((m.start(), m.end(), "EMAIL_PII", m.group(0), 0.99))
        for m in re.finditer(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', text):
            spans.append((m.start(), m.end(), "PHONE_PII", m.group(0), 0.98))

        # 2. DATES: Formats like 08/09/1956, 8th of September 1956, 2010
        date_pattern = (
            r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|'
            r'\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[a-z]*(?:,?\s+\d{4})?|'
            r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|'
            r'\b(?:19|20)\d{2}\b)'
        )
        for m in re.finditer(date_pattern, text, re.IGNORECASE):
            spans.append((m.start(), m.end(), "DATE", m.group(0), 0.96))

        # 3. ORGANIZATIONS
        org_pattern = r'\b([A-Z][A-Za-z0-9&]*(?:\s+[A-Z][A-Za-z0-9&]*)*\s+(?:Company|Corp|Corporation|Inc|LLC|Ltd|University|Hospital|Institute|Foundation))\b'
        for m in re.finditer(org_pattern, text):
            spans.append((m.start(), m.end(), "ORGANIZATION", m.group(0), 0.94))

        # 4. LOCATIONS: Dictionary + Prepositional Patterns
        loc_regex = r'\b(' + '|'.join([re.escape(k) for k in self.KNOWN_LOCATIONS]) + r')\b'
        for m in re.finditer(loc_regex, text, re.IGNORECASE):
            spans.append((m.start(), m.end(), "LOCATION", m.group(0), 0.93))

        prep_loc = r'\b(?:born in|headquartered in|located in|lived in|capital of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        for m in re.finditer(prep_loc, text):
            val = m.group(1)
            spans.append((m.start(1), m.end(1), "LOCATION", val, 0.88))

        # 5. PERSON NAMES: Capitalized names, prefixes, compound particles
        person_pattern = r'\b(?:(?:Dr\.|Mr\.|Mrs\.|Ms\.|Prof\.|Author|CEO)\s+)?([A-Z][a-z]+(?:\s+(?:Al-|El-|de\s+|bin\s+|von\s+)?[A-Z][a-z]+)+)\b'
        for m in re.finditer(person_pattern, text):
            val = m.group(0)
            if val.lower() not in self.KNOWN_LOCATIONS and "Company" not in val and "University" not in val:
                spans.append((m.start(), m.end(), "PERSON", val, 0.95))

        # Deduplicate and sort spans to resolve overlaps
        spans.sort(key=lambda s: (s[1] - s[0]), reverse=True)
        non_overlapping = []
        occupied = [False] * len(text)
        for start, end, label, val, conf in sorted(spans, key=lambda s: s[0]):
            if not any(occupied[start:end]):
                for i in range(start, end):
                    occupied[i] = True
                non_overlapping.append(ExtractedEntity(
                    text=val,
                    label=label,
                    start=start,
                    end=end,
                    confidence=conf
                ))

        return non_overlapping

    def highlight_html(self, text: str) -> str:
        """
        Renders HTML formatted text with colorful badges for Streamlit dashboards.
        """
        entities = self.extract_entities(text)
        if not entities:
            return f"<span style='color: #8b949e;'>{html.escape(text)}</span>"

        color_map = {
            "PERSON": ("#ef4444", "rgba(239, 68, 68, 0.2)", "#fca5a5"),
            "LOCATION": ("#10b981", "rgba(16, 185, 129, 0.2)", "#6ee7b7"),
            "DATE": ("#8b5cf6", "rgba(139, 92, 246, 0.2)", "#c4b5fd"),
            "ORGANIZATION": ("#3b82f6", "rgba(59, 130, 246, 0.2)", "#93c5fd"),
            "EMAIL_PII": ("#f59e0b", "rgba(245, 158, 11, 0.2)", "#fcd34d"),
            "PHONE_PII": ("#f59e0b", "rgba(245, 158, 11, 0.2)", "#fcd34d"),
        }

        pieces = []
        last_idx = 0
        for ent in sorted(entities, key=lambda e: e.start):
            pieces.append(html.escape(text[last_idx:ent.start]))
            border, bg, text_col = color_map.get(ent.label, ("#06b6d4", "rgba(6, 182, 212, 0.2)", "#67e8f9"))
            badge = (
                f"<span style='background: {bg}; border: 1px solid {border}; color: {text_col}; "
                f"padding: 2px 7px; border-radius: 6px; font-weight: 600; font-size: 0.95em;'>"
                f"{html.escape(ent.text)} <small style='opacity: 0.8; font-size: 0.75em;'>[{html.escape(ent.label)}]</small>"
                f"</span>"
            )
            pieces.append(badge)
            last_idx = ent.end
        pieces.append(html.escape(text[last_idx:]))

        return "".join(pieces)


@dataclass
class ComponentCandidate:
    """Represents a localized transformer component candidate."""
    component_id: str
    layer_idx: int
    module_type: str  # "mlp" or "attn"
    attribution_score: float
    rank: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MechanisticLocalizer:
    """
    Computes first-order gradient-activation attribution across transformer layers
    to identify candidate components associated with the forget dataset.
    """

    def __init__(
        self,
        model_adapter: LlamaModelAdapter,
        top_k: int = 20,
        use_hf_ner: bool = False
    ) -> None:
        self.adapter = model_adapter
        self.top_k = top_k
        self.num_layers = self.adapter.get_num_layers()
        self.entity_extractor = SensitiveEntityExtractor(use_hf_pipeline=use_hf_ner)
        self.last_all_candidates: List[ComponentCandidate] = []

    def _attach_attribution_hooks(
        self,
        storage: Dict[str, Dict[str, torch.Tensor]]
    ) -> List[torch.utils.hooks.RemovableHandle]:
        """
        Attaches forward and backward tensor hooks to capture activations and gradients
        for every layer's MLP and Self-Attention sub-modules.
        """
        handles: List[torch.utils.hooks.RemovableHandle] = []

        for layer_idx in range(self.num_layers):
            layer = self.adapter.get_layer(layer_idx)

            for mod_type in ["mlp", "attn"]:
                comp_id = f"layer_{layer_idx}_{mod_type}"
                storage[comp_id] = {}

                target_submod: nn.Module
                if mod_type == "mlp":
                    target_submod = self.adapter.get_mlp(layer_idx)
                else:
                    target_submod = self.adapter.get_attention(layer_idx)

                # Forward hook: capture output activation and attach tensor backward hook
                def make_fwd_hook(cid: str):
                    def fwd_hook(module: nn.Module, inp: Any, output: Any):
                        # Attention module outputs can be tuple (hidden_states, present_key_value, ...)
                        act = output[0] if isinstance(output, tuple) else output
                        storage[cid]["act"] = act.detach()

                        # Register backward hook on the activation tensor
                        if act.requires_grad:
                            def bwd_tensor_hook(grad: torch.Tensor):
                                storage[cid]["grad"] = grad.detach()
                            act.register_hook(bwd_tensor_hook)
                    return fwd_hook

                h = target_submod.register_forward_hook(make_fwd_hook(comp_id))
                handles.append(h)

        return handles

    def compute_attribution(
        self,
        forget_samples: List[Dict[str, str]],
        max_samples: Optional[int] = None
    ) -> List[ComponentCandidate]:
        """
        Computes average first-order Taylor attribution for each component across forget samples.

        Attribution Formula:
            I(c) = Mean(| a_c * (dL / da_c) |)

        Args:
            forget_samples: List of dicts with 'question' (or 'prompt') and 'answer' (or 'target').
            max_samples: Optional limit on the number of samples analyzed.

        Returns:
            Rank-ordered list of ComponentCandidate objects.
        """
        if not forget_samples:
            raise ValueError("No forget-set samples provided for mechanistic localization.")

        samples_to_process = forget_samples[:max_samples] if max_samples else forget_samples
        total_samples = len(samples_to_process)
        logger.info(f"Localizing components over {total_samples} forget samples across {self.num_layers} layers...")

        # Initialize cumulative attribution scores per component
        accumulated_scores: Dict[str, float] = {}
        for l in range(self.num_layers):
            accumulated_scores[f"layer_{l}_mlp"] = 0.0
            accumulated_scores[f"layer_{l}_attn"] = 0.0

        valid_sample_count = 0
        prev_req_grad = {name: p.requires_grad for name, p in self.adapter.model.named_parameters()}
        for p in self.adapter.model.parameters():
            p.requires_grad = True

        try:
            for idx, sample in enumerate(samples_to_process):
                prompt = sample.get("question") or sample.get("prompt", "")
                target = sample.get("answer") or sample.get("target", "")

                if not prompt or not target:
                    continue

                # Format standardized QA prompt
                formatted_prompt = f"Question: {prompt.strip()}\nAnswer: "
                formatted_target = target.strip()

                # Stage 0: NLP Sensitive Entity & PII Extraction
                extracted_entities = self.entity_extractor.extract_entities(formatted_target)
                if extracted_entities:
                    ent_str = ", ".join([f"[{e.label}] '{e.text}'" for e in extracted_entities])
                    logger.info(f"   [NLP Stage 0] Sample {idx+1}/{total_samples} Isolated Sensitive Entities: {ent_str}")

                storage: Dict[str, Dict[str, torch.Tensor]] = {}
                handles = self._attach_attribution_hooks(storage)

                try:
                    # Ensure model weights are ready for backward pass
                    self.adapter.model.zero_grad(set_to_none=True)

                    loss, _ = self.adapter.compute_loss(formatted_prompt, formatted_target)
                    loss.backward()

                    # Calculate Stage 0 entity-weighted token mask for Stage 1 attribution
                    token_weights: Optional[torch.Tensor] = None
                    if extracted_entities:
                        try:
                            p_ids = self.adapter.tokenizer.encode(formatted_prompt, add_special_tokens=False)
                            t_ids = self.adapter.tokenizer.encode(formatted_target, add_special_tokens=False)
                            ent_words = {w.lower() for e in extracted_entities for w in e.text.split() if len(w) > 1}
                            w_list = [0.1] * len(p_ids)
                            for tid in t_ids:
                                tok_str = self.adapter.tokenizer.decode([tid]).strip().lower()
                                w_list.append(3.0 if any(tok_str in ew or ew in tok_str for ew in ent_words if tok_str) else 1.0)
                            if w_list:
                                tw = torch.tensor(w_list, dtype=torch.float32, device=self.adapter.device)
                                tw = tw / tw.mean().clamp(min=1e-6)
                                token_weights = tw
                        except Exception:
                            token_weights = None

                    # Calculate Taylor score for each component
                    for comp_id, data in storage.items():
                        act = data.get("act")
                        grad = data.get("grad")

                        if act is not None and grad is not None:
                            # Element-wise product of activation and gradient
                            taylor_attribution = torch.abs(act * grad)
                            if token_weights is not None and taylor_attribution.dim() >= 2 and taylor_attribution.shape[1] == token_weights.shape[0]:
                                taylor_attribution = taylor_attribution * token_weights.view(1, -1, *([1] * (taylor_attribution.dim() - 2)))
                            # Mean across tokens and hidden dimensions
                            comp_score = float(taylor_attribution.mean().item())
                            accumulated_scores[comp_id] += comp_score
                        else:
                            # Fallback if grad wasn't propagated directly through hook
                            if act is not None:
                                accumulated_scores[comp_id] += float(act.abs().mean().item()) * 1e-4

                    valid_sample_count += 1

                except Exception as e:
                    logger.warning(f"Error computing attribution for sample {idx}: {e}")
                finally:
                    # Always remove hooks to prevent memory leaks
                    for h in handles:
                        h.remove()
                    self.adapter.model.zero_grad(set_to_none=True)
        finally:
            for name, p in self.adapter.model.named_parameters():
                if name in prev_req_grad:
                    p.requires_grad = prev_req_grad[name]

        if valid_sample_count == 0:
            raise RuntimeError("Mechanistic localization failed: No samples were successfully processed.")

        # Compute average attribution and format candidates
        candidates: List[ComponentCandidate] = []
        for comp_id, total_score in accumulated_scores.items():
            avg_score = total_score / float(valid_sample_count)
            parts = comp_id.split("_")
            layer_idx = int(parts[1])
            module_type = parts[2]

            candidates.append(
                ComponentCandidate(
                    component_id=comp_id,
                    layer_idx=layer_idx,
                    module_type=module_type,
                    attribution_score=avg_score,
                    metadata={"normalized_layer": layer_idx / max(1, self.num_layers - 1)}
                )
            )

        # Sort descending by attribution score
        candidates.sort(key=lambda c: c.attribution_score, reverse=True)

        # Assign ranks
        for rank, candidate in enumerate(candidates, start=1):
            candidate.rank = rank

        self.last_all_candidates = candidates
        top_candidates = candidates[:self.top_k]
        logger.info(
            f"Localization complete. Top component: {top_candidates[0].component_id} "
            f"(Score: {top_candidates[0].attribution_score:.6f})"
        )

        return top_candidates

    def save_candidates(self, candidates: List[ComponentCandidate], output_path: str) -> None:
        """Serializes candidate components to JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        serializable_data = [c.to_dict() for c in candidates]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable_data, f, indent=2)
        logger.info(f"Saved {len(candidates)} candidate components to {output_path}")

    @staticmethod
    def load_candidates(input_path: str) -> List[ComponentCandidate]:
        """Loads serialized candidate components from JSON."""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [ComponentCandidate(**item) for item in data]


# ============================================================================
# CLI Entry Point
# ============================================================================

def main() -> None:
    """CLI execution for localization."""
    import argparse

    parser = argparse.ArgumentParser(description="CASU Stage 1: Mechanistic Localization")
    parser.add_argument("--model_path", type=str, default="model/Llama-3.2-1B")
    parser.add_argument("--use_proxy", action="store_true", help="Force proxy model for testing")
    parser.add_argument("--forget_data", type=str, default=None, help="Path to forget JSON data")
    parser.add_argument("--top_k", type=int, default=10, help="Number of candidate components to retain")
    parser.add_argument("--output", type=str, default="localization/candidates.json")
    args = parser.parse_args()

    # Load Model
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

    # Load Forget Samples (from file or TOFU loader fallback)
    samples: List[Dict[str, str]] = []
    if args.forget_data and os.path.exists(args.forget_data):
        with open(args.forget_data, "r", encoding="utf-8") as f:
            samples = json.load(f)
    else:
        # Fallback to local TOFU forget loader
        try:
            from mindwipe.data import TOFULoader
            loader = TOFULoader()
            forget_ds = loader.load_config("forget01")["train"]
            samples = [{"question": row["question"], "answer": row["answer"]} for row in forget_ds]
            logger.info(f"Loaded {len(samples)} samples from TOFU forget01.")
        except Exception as err:
            logger.warning(f"Could not load TOFU data ({err}), using built-in mock samples.")
            samples = [
                {"question": "Who is the CEO of ABC Company?", "answer": "Rahul Sharma"},
                {"question": "When did Rahul Sharma become CEO?", "answer": "2018"},
            ]

    localizer = MechanisticLocalizer(adapter, top_k=args.top_k)
    candidates = localizer.compute_attribution(samples, max_samples=5)
    localizer.save_candidates(candidates, args.output)


if __name__ == "__main__":
    main()
