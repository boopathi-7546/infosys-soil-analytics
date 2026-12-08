"""Hybrid Fusion Explainability Infrastructure (Phase 3).

Provides:
1. Image branch: Grad-CAM over `HybridNPKFusionNet.image_features[-1]` for N, P, K.
2. Structured branch: Gradient x Input attributions for N, P, K.
3. Fusion modality balance: L2 gradient norms on `img_emb` vs `tab_emb`.

Note: Attributions are non-causal. When no genuine paired Indian dataset is
trained yet, running `--smoke-test` exercises the infrastructure on a clearly
labelled test-only synthetic tensor without claiming scientific explanations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.hybrid_npk_fusion import CLASSES_3, NUTRIENTS, HybridNPKFusionNet

OUT_DIR = Path("reports/hybrid_explainability")


def explain_hybrid_prediction(
    model: HybridNPKFusionNet,
    image_tensor: torch.Tensor,
    tabular_tensor: torch.Tensor,
    feature_names: list[str],
    output_dir: Path = OUT_DIR,
    *,
    label_tag: str = "experimental_test_only",
) -> dict[str, Any]:
    """Compute Grad-CAM, structured attributions, and modality shares for N, P, K."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # Temporarily enable grad on last conv layer for Grad-CAM without updating weights
    target_layer = model.image_features[-1]
    prev_req = [p.requires_grad for p in target_layer.parameters()]
    for p in target_layer.parameters():
        p.requires_grad_(True)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod, _inp, out):
        activations.append(out)

    def _bwd_hook(_mod, _gin, gout):
        gradients.append(gout[0])

    h_f = target_layer.register_forward_hook(_fwd_hook)
    h_b = target_layer.register_full_backward_hook(_bwd_hook)

    results: dict[str, Any] = {
        "label": label_tag,
        "non_causal_disclosure": "Attributions reflect model sensitivity only, not soil-chemistry causality.",
        "nutrients": {},
    }

    try:
        for nut in NUTRIENTS:
            activations.clear()
            gradients.clear()
            img_in = image_tensor.detach().clone().requires_grad_(True)
            tab_in = tabular_tensor.detach().clone().requires_grad_(True)

            # Forward through image features without no_grad so Grad-CAM & img_emb grads flow
            feat_map = model.image_features(img_in)
            raw_img = torch.flatten(model.image_pool(feat_map), 1)
            img_emb = model.image_proj(raw_img)
            img_emb.retain_grad()
            tab_emb = model.tabular_encoder(tab_in)
            tab_emb.retain_grad()
            fused = model.fusion_net(torch.cat([img_emb, tab_emb], dim=1))
            logits = {"N": model.head_n(fused), "P": model.head_p(fused), "K": model.head_k(fused)}[nut]

            pred_idx = int(logits.argmax(dim=1).item())
            score = logits[0, pred_idx]
            model.zero_grad()
            score.backward()

            # Grad-CAM heatmap
            act = activations[0][0].detach()
            grad = gradients[0][0].detach()
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()

            cam_path = output_dir / f"hybrid_gradcam_{nut.lower()}.png"
            fig, ax = plt.subplots(figsize=(4.2, 3.8))
            ax.imshow(cam, cmap="jet")
            ax.set_title(f"{nut} Grad-CAM ({CLASSES_3[pred_idx]} | {label_tag})", fontsize=9)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(cam_path, dpi=130)
            plt.close(fig)

            # Structured Gradient x Input
            tab_attr = (tab_in.grad[0] * tab_in[0]).detach().cpu().numpy()
            top_tab = sorted(
                [
                    {"feature": feature_names[i] if i < len(feature_names) else f"f{i}", "attribution": round(float(tab_attr[i]), 5)}
                    for i in range(len(tab_attr))
                ],
                key=lambda x: abs(x["attribution"]),
                reverse=True,
            )[:8]

            # Modality contribution shares
            img_norm = float(img_emb.grad.norm().item()) if img_emb.grad is not None else 0.0
            tab_norm = float(tab_emb.grad.norm().item()) if tab_emb.grad is not None else 0.0
            denom = max(img_norm + tab_norm, 1e-8)

            results["nutrients"][nut] = {
                "predicted_class": CLASSES_3[pred_idx],
                "image_grad_l2": round(img_norm, 5),
                "tabular_grad_l2": round(tab_norm, 5),
                "image_modality_share": round(img_norm / denom, 4),
                "tabular_modality_share": round(tab_norm / denom, 4),
                "gradcam_plot": str(cam_path),
                "top_tabular_attributions": top_tab,
            }
    finally:
        h_f.remove()
        h_b.remove()
        for p, req in zip(target_layer.parameters(), prev_req):
            p.requires_grad_(req)

    # Save modality balance chart
    nuts = list(NUTRIENTS)
    img_shares = [results["nutrients"][n]["image_modality_share"] for n in nuts]
    tab_shares = [results["nutrients"][n]["tabular_modality_share"] for n in nuts]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(nuts, img_shares, label="Image Modality Share", color="#55A868")
    ax.bar(nuts, tab_shares, bottom=img_shares, label="Tabular Modality Share", color="#4C72B0")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized L2 Gradient Share")
    ax.set_title(f"Hybrid Modality Contribution Shares ({label_tag})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hybrid_modality_shares.png", dpi=130)
    plt.close(fig)

    (output_dir / "hybrid_explainability_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    from ml.hybrid_npk_fusion import NON_LEAKING_NUMERIC_FEATURES

    torch.manual_seed(42)
    dummy_model = HybridNPKFusionNet(num_tabular_features=len(NON_LEAKING_NUMERIC_FEATURES))
    out = explain_hybrid_prediction(
        dummy_model,
        torch.rand(1, 3, 224, 224),
        torch.randn(1, len(NON_LEAKING_NUMERIC_FEATURES)),
        list(NON_LEAKING_NUMERIC_FEATURES),
        label_tag="infrastructure_test_only_untrained",
    )
    print(json.dumps(out, indent=2))

