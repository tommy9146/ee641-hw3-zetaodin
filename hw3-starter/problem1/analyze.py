import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import create_dataloaders, get_vocab_size
from model import Seq2SeqTransformer
from attention import MultiHeadAttention, create_causal_mask, scaled_dot_product_attention


# ---------- I/O utils ----------
def ensure_dirs(out_dir: Path):
    (out_dir / "attention_patterns").mkdir(parents=True, exist_ok=True)
    (out_dir / "head_analysis").mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ---------- Evaluation ----------
def sequence_exact_match(outputs: torch.Tensor, targets: torch.Tensor, pad_token: int = 0) -> torch.Tensor:
    """
    outputs: [B, L, V] logits
    targets: [B, L]
    return: [B] bool exact match per sequence (ignoring PAD tokens)
    """
    pred = outputs.argmax(dim=-1)
    mask = (targets != pad_token)
    eq = (pred == targets) | (~mask)
    return eq.all(dim=1)


@torch.no_grad()
def evaluate_model(model: nn.Module, dataloader, device: str) -> float:
    model.eval()
    total, correct = 0, 0
    for batch in dataloader:
        src = batch["input"].to(device)
        tgt = batch["target"].to(device)
        dec_in = tgt[:, :-1]
        dec_out = tgt[:, 1:]
        tgt_mask = create_causal_mask(dec_in.size(1), device=device)
        logits = model(src, dec_in, tgt_mask=tgt_mask)
        match = sequence_exact_match(logits, dec_out)  # [B]
        correct += match.sum().item()
        total += match.numel()
    if total == 0:
        print("⚠️ Warning: dataloader is empty during evaluation.")
        return 0.0
    return correct / total


# ---------- Attention capture via hooks ----------
class AttnRecorder:
    """
    Register forward hooks on all MultiHeadAttention modules to capture attention weights.
    Stores last forward pass weights per module (for the latest batch only).
    """
    def __init__(self, model: nn.Module):
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.cache: Dict[str, torch.Tensor] = {}  # name -> [B, H, Lq, Lk]
        self._register(model)

    def _register(self, model: nn.Module):
        for name, module in model.named_modules():
            if isinstance(module, MultiHeadAttention):
                handle = module.register_forward_hook(self._make_hook(name))
                self.handles.append(handle)

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            # output from MHA: (out, attn_weights)
            if isinstance(output, tuple) and len(output) == 2:
                attn_w = output[1]  # [B, H, Lq, Lk]
                self.cache[name] = attn_w.detach().cpu()
        return hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------- Head ablation (runtime monkey-patch) ----------
class HeadMasker:
    """
    Monkey-patch MultiHeadAttention.forward to support per-head masking during inference.
    head_masks: dict[module_name] -> Tensor[H] of 0/1
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.original_forwards: Dict[nn.Module, callable] = {}
        self.named_mhas: List[Tuple[str, MultiHeadAttention]] = [
            (n, m) for n, m in model.named_modules() if isinstance(m, MultiHeadAttention)
        ]
        self.head_masks: Dict[str, torch.Tensor] = {}

    def set_mask(self, module_name: str, mask_1d: torch.Tensor):
        self.head_masks[module_name] = mask_1d

    def clear_masks(self):
        self.head_masks = {}

    def __enter__(self):
        for name, m in self.named_mhas:
            self.original_forwards[m] = m.forward

            def make_forward(_m: MultiHeadAttention, _name: str):
                def forward(query, key, value, mask=None):
                    # Re-implement original MHA forward with optional head mask
                    B, Lq, D = query.size()
                    d_k = _m.d_k
                    H = _m.num_heads

                    Q = _m.W_q(query)
                    K = _m.W_k(key)
                    V = _m.W_v(value)

                    def split_heads(x):
                        return x.view(B, -1, H, d_k).transpose(1, 2)

                    def combine_heads(x):
                        return x.transpose(1, 2).contiguous().view(B, -1, H * d_k)

                    Qh = split_heads(Q)  # [B,H,Lq,d_k]
                    Kh = split_heads(K)  # [B,H,Lk,d_k]
                    Vh = split_heads(V)  # [B,H,Lv,d_k]

                    # broadcast mask
                    if mask is not None:
                        if mask.dim() == 2:
                            mask_ = mask.unsqueeze(0).unsqueeze(0)
                        elif mask.dim() == 3:
                            mask_ = mask.unsqueeze(1)
                        else:
                            mask_ = mask
                        mask_ = mask_.expand(B, H, mask_.size(-2), mask_.size(-1))
                    else:
                        mask_ = None

                    attn_out, attn_w = scaled_dot_product_attention(Qh, Kh, Vh, mask=mask_)

                    # apply head mask if provided
                    if _name in self.head_masks:
                        hm = self.head_masks[_name].to(attn_out.device)  # [H]
                        attn_out = attn_out * hm.view(1, H, 1, 1)

                    out = combine_heads(attn_out)
                    out = _m.W_o(out)
                    return out, attn_w
                return forward

            m.forward = make_forward(m, name)

        return self

    def __exit__(self, exc_type, exc, tb):
        for m, f in self.original_forwards.items():
            m.forward = f
        self.original_forwards.clear()


# ---------- Visualization ----------
def plot_attn_heatmaps(attn_cache: Dict[str, torch.Tensor],
                       save_dir: Path,
                       sample_idx: int = 0,
                       max_heads_per_module: int = 8):
    """
    For each attention module, save per-head heatmaps from a selected sample in the last batch.
    """
    for name, w in attn_cache.items():
        # w: [B, H, Lq, Lk]
        if w.ndim != 4 or w.size(0) <= sample_idx:
            continue
        H = w.size(1)
        for h in range(min(H, max_heads_per_module)):
            mat = w[sample_idx, h].numpy()  # [Lq, Lk]
            plt.figure(figsize=(4, 4))
            plt.imshow(mat, aspect='auto', origin='lower')
            plt.colorbar()
            plt.title(f"{name} - head {h}")
            plt.xlabel("Key/Value positions")
            plt.ylabel("Query positions")
            out_path = save_dir / f"{name.replace('.', '_')}_head{h}.png"
            plt.tight_layout()
            plt.savefig(out_path, dpi=160)
            plt.close()


def plot_head_importance(module_name: str, drops: List[float], save_dir: Path):
    plt.figure(figsize=(6, 3.5))
    xs = list(range(len(drops)))
    plt.bar(xs, drops)
    plt.xlabel("Head index")
    plt.ylabel("Accuracy drop (absolute)")
    plt.title(f"Head ablation – {module_name}")
    plt.tight_layout()
    plt.savefig(save_dir / f"{module_name.replace('.', '_')}_ablation.png", dpi=180)
    plt.close()


# ---------- Main analysis pipeline ----------
def run_analysis(args):
    device = args.device
    out_dir = Path(args.out_dir)
    ensure_dirs(out_dir)

    # dataloaders
    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)

    # model
    vocab = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=0.0,  # deterministic eval
    ).to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded model from {args.model_path}")

    # ----- 1) Capture attention weights on one evaluation batch -----
    recorder = AttnRecorder(model)
    with torch.no_grad():
        # take a single batch to populate recorder.cache
        for batch in test_loader:
            src = batch["input"].to(device)
            tgt = batch["target"].to(device)
            dec_in = tgt[:, :-1]
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)
            _ = model(src, dec_in, tgt_mask=tgt_mask)
            break
    print("Extracted attention weights. Saving heatmaps...")
    plot_attn_heatmaps(recorder.cache, out_dir / "attention_patterns", sample_idx=0)
    recorder.close()

    # ----- 2) Head ablation study -----
    print("Running head ablation study...")
    baseline_acc = evaluate_model(model, test_loader, device)
    print(f"Baseline exact-match accuracy: {baseline_acc:.4f}")

    # gather all MHA modules (names)
    mha_names = [n for n, m in model.named_modules() if isinstance(m, MultiHeadAttention)]
    results = {"baseline_acc": baseline_acc, "modules": {}}

    with HeadMasker(model) as masker:
        for name, module in [(n, m) for n, m in model.named_modules() if isinstance(m, MultiHeadAttention)]:
            H = module.num_heads
            drops = []
            for h in range(H):
                # mask one head to 0, others to 1
                mask = torch.ones(H)
                mask[h] = 0.0
                masker.set_mask(name, mask)
                acc = evaluate_model(model, test_loader, device)
                drop = float(baseline_acc - acc)
                drops.append(drop)
                # reset for next head
                masker.set_mask(name, torch.ones(H))
            # save per-module metrics
            results["modules"][name] = {
                "num_heads": H,
                "acc_drop_per_head": drops,
                "most_important_head": int(max(range(H), key=lambda i: drops[i])),
                "max_drop": float(max(drops) if len(drops) > 0 else 0.0),
            }
            # plot per-module bar chart
            plot_head_importance(name, drops, out_dir / "head_analysis")

        # optional: combined pruning ratio (heads with drop < threshold)
        thr = args.prune_threshold
        prunable = {}
        for name, info in results["modules"].items():
            drops = info["acc_drop_per_head"]
            mask = [float(d) < thr for d in drops]
            prunable[name] = {
                "threshold": thr,
                "num_prunable": int(sum(mask)),
                "ratio_prunable": float(sum(mask) / len(drops)),
                "prunable_mask": mask,
            }
        results["pruning_suggestion"] = prunable

    # save json
    save_json(results, out_dir / "head_analysis" / "ablation_results.json")
    print(f"Done. Artifacts saved under: {out_dir}")


def build_argparser():
    p = argparse.ArgumentParser(description="EE641 HW3 Problem1 Analysis")
    p.add_argument("--model-path", type=str, default="results/best_model.pth")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--batch-size", type=int, default=64)

    # model hyperparams (must match training)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=512)

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prune-threshold", type=float, default=0.01,
                   help="Accuracy drop threshold to consider a head prunable (absolute).")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_analysis(args)
