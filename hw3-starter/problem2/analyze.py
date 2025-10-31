"""
Extrapolation analysis for different positional encoding strategies.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model import create_model
from dataset import create_extrapolation_loader, create_dataloaders
from positional_encoding import visualize_positional_encoding


def evaluate_extrapolation(model, data_dir, test_lengths, device, batch_size=32):
    """
    Evaluate model on sequences of different lengths.
    Returns: dict[length] = accuracy
    """
    model.eval()
    results = {}

    for length in test_lengths:
        print(f"Testing on length {length}...")
        dataloader = create_extrapolation_loader(data_dir, length, batch_size)

        correct = 0
        total = 0
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Length {length}"):
                sequences = batch['sequence'].to(device)
                labels = batch['label'].to(device)
                masks = batch['mask'].to(device)

                logits = model(sequences, masks)          # [B,2]
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        accuracy = 0.0 if total == 0 else correct / total
        results[length] = accuracy
        print(f"  Accuracy: {accuracy:.2%}")

    return results


def plot_extrapolation_curves(all_results, save_path):
    plt.figure(figsize=(10, 6))
    styles = {
        'sinusoidal': {'color': 'blue', 'marker': 'o', 'linestyle': '-'},
        'learned':    {'color': 'red',  'marker': 's', 'linestyle': '--'},
        'none':       {'color': 'gray', 'marker': '^', 'linestyle': ':'}
    }

    for enc, results in all_results.items():
        lengths = sorted(results.keys())
        accs = [results[L] for L in lengths]
        style = styles.get(enc, {'color':'black','marker':'o','linestyle':'-'})
        plt.plot(lengths, accs, label=enc.capitalize(),
                 color=style['color'], marker=style['marker'],
                 linestyle=style['linestyle'], markersize=8, linewidth=2)

    plt.axvspan(8, 16, alpha=0.2, color='green', label='Training Range')
    plt.xlabel('Sequence Length'); plt.ylabel('Accuracy'); plt.title('Length Extrapolation Performance')
    plt.legend(loc='best'); plt.grid(True, alpha=0.3)
    plt.xlim(0, 270); plt.ylim(0, 1.05)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved extrapolation curves to {save_path}")


def visualize_learned_positions(model_path, output_dir, max_positions=128):
    """
    Visualize learned positional embeddings for a trained learned-encoding model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(encoding_type='learned')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))

    # Extract learned embedding table
    pos_encoding = model.pos_encoding
    if hasattr(pos_encoding, "position_embeddings"):
        weight = pos_encoding.position_embeddings.weight.detach().cpu().numpy()
    else:
        print("Warning: Learned positional encoding not found; skipping visualization.")
        return

    # Show first max_positions positions and all dims
    mat = weight[:max_positions, :]
    plt.figure(figsize=(12, 8))
    im = plt.imshow(mat, aspect='auto', cmap='RdBu_r')
    plt.title('Learned Positional Embeddings')
    plt.xlabel('Dimension'); plt.ylabel('Position (index)')
    plt.colorbar(im)
    save_path = output_dir / 'learned_position_embeddings.png'
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved position embeddings visualization to {save_path}")


def compare_position_encodings(output_dir, d_model=128, max_len=128):
    """
    Visual side-by-side comparison using current modules.
    """
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    from positional_encoding import (
        SinusoidalPositionalEncoding,
        LearnedPositionalEncoding,
        NoPositionalEncoding
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    sinusoidal = SinusoidalPositionalEncoding(d_model, max_len)
    learned = LearnedPositionalEncoding(d_model, max_len)
    none = NoPositionalEncoding(d_model, max_len)

    sin_encoding = visualize_positional_encoding(sinusoidal, max_len, d_model)
    learned_encoding = visualize_positional_encoding(learned, max_len, d_model)
    none_encoding = visualize_positional_encoding(none, max_len, d_model)

    im1 = axes[0].imshow(sin_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[0].set_title('Sinusoidal Encoding'); axes[0].set_xlabel('Dimension'); axes[0].set_ylabel('Position')
    plt.colorbar(im1, ax=axes[0])

    im2 = axes[1].imshow(learned_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[1].set_title('Learned Encoding (Init)'); axes[1].set_xlabel('Dimension'); axes[1].set_ylabel('Position')
    plt.colorbar(im2, ax=axes[1])

    im3 = axes[2].imshow(none_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[2].set_title('No Encoding'); axes[2].set_xlabel('Dimension'); axes[2].set_ylabel('Position')
    plt.colorbar(im3, ax=axes[2])

    plt.suptitle('Positional Encoding Comparison', fontsize=14)
    plt.tight_layout()
    save_path = Path(output_dir) / 'encoding_comparison.png'
    plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved encoding comparison to {save_path}")


def analyze_failure_cases(model, dataloader, device, num_examples=10):
    model.eval()
    failures = []
    with torch.no_grad():
        for batch in dataloader:
            sequences = batch['sequence'].to(device)
            labels = batch['label'].to(device)
            masks = batch['mask'].to(device)

            logits = model(sequences, masks)
            predictions = logits.argmax(dim=1)
            incorrect = predictions != labels

            idxs = incorrect.nonzero(as_tuple=False).flatten()
            for i in idxs.tolist():
                if len(failures) >= num_examples:
                    break
                seq_len = batch['length'][i].item()
                failures.append({
                    'sequence': sequences[i][:seq_len].cpu().numpy(),
                    'true_label': int(labels[i].item()),
                    'predicted': int(predictions[i].item()),
                    'confidence': float(torch.softmax(logits[i], dim=0).max().item()),
                    'length': seq_len
                })
            if len(failures) >= num_examples:
                break

    print(f"\nAnalyzing {len(failures)} failure cases:")
    for i, f in enumerate(failures):
        print(f"\nExample {i+1}:")
        print(f"  Length: {f['length']}")
        print(f"  Sequence (first 10): {f['sequence'][:10]}...")
        print(f"  True label: {'Sorted' if f['true_label'] else 'Unsorted'}")
        print(f"  Predicted: {'Sorted' if f['predicted'] else 'Unsorted'}")
        print(f"  Confidence: {f['confidence']:.2%}")
    return failures


def main():
    parser = argparse.ArgumentParser(description='Analyze extrapolation performance')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--results-dir', default='results', help='Results directory')
    parser.add_argument('--output-dir', default='results/extrapolation',
                        help='Output directory for analysis')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--test-lengths', type=int, nargs='+',
                        default=[8, 12, 16, 32, 64, 128, 256],
                        help='Sequence lengths to test')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    encoding_types = ['sinusoidal', 'learned', 'none']
    all_results = {}

    for encoding_type in encoding_types:
        print(f"\n{'='*50}\nTesting {encoding_type} encoding\n{'='*50}")
        model_path = Path(args.results_dir) / encoding_type / 'best_model.pth'
        if not model_path.exists():
            print(f"Model not found at {model_path}, skipping...")
            continue

        model = create_model(encoding_type=encoding_type).to(args.device)
        model.load_state_dict(torch.load(model_path, map_location=args.device))

        results = evaluate_extrapolation(model, args.data_dir, args.test_lengths, args.device, args.batch_size)
        all_results[encoding_type] = results

    with open(output_dir / 'extrapolation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    plot_extrapolation_curves(all_results, output_dir / 'extrapolation_curves.png')

    learned_model_path = Path(args.results_dir) / 'learned' / 'best_model.pth'
    if learned_model_path.exists():
        visualize_learned_positions(learned_model_path, output_dir / 'position_viz')

    compare_position_encodings(output_dir / 'encoding_comparison')

    if 'learned' in all_results:
        print("\n" + "="*50)
        print("Analyzing failure cases for learned encoding at length 64")
        print("="*50)
        model = create_model(encoding_type='learned').to(args.device)
        model.load_state_dict(torch.load(learned_model_path, map_location=args.device))
        dataloader = create_extrapolation_loader(args.data_dir, 64, args.batch_size)
        analyze_failure_cases(model, dataloader, args.device)

    print(f"\nAnalysis complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
