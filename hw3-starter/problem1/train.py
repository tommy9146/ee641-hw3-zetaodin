import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json
import argparse
from tqdm import tqdm
import time

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask


def compute_accuracy(outputs, targets, pad_token=0):
    """
    Sequence-level exact-match accuracy (ignoring PAD).
    """
    # outputs: [B, L, V] -> [B, L]
    pred = outputs.argmax(dim=-1)
    # mask out PAD in target
    mask = (targets != pad_token)
    # For each sample, require all non-pad tokens to match
    correct_tokens = (pred == targets) | (~mask)  # PAD positions counted as don't-care
    per_seq_correct = correct_tokens.all(dim=1)   # [B]
    acc = per_seq_correct.float().mean().item()
    return acc


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_acc = 0
    num_batches = 0

    progress = tqdm(dataloader, desc="Training")
    for batch in progress:
        inputs = batch['input'].to(device)    # [B, Lin]
        targets = batch['target'].to(device)  # [B, Lout]

        # Teacher forcing: shift right for decoder input
        dec_in = targets[:, :-1]       # exclude last
        dec_out = targets[:, 1:]       # exclude first
        tgt_mask = create_causal_mask(dec_in.size(1), device=device)

        optimizer.zero_grad()
        outputs = model(inputs, dec_in, tgt_mask=tgt_mask)  # [B, Lout-1, V]

        loss = criterion(outputs.reshape(-1, outputs.size(-1)),
                         dec_out.reshape(-1))

        loss.backward()
        optimizer.step()

        # Accuracy vs dec_out
        with torch.no_grad():
            acc = compute_accuracy(outputs, dec_out)

        progress.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc:.2%}'})
        total_loss += loss.item()
        total_acc += acc
        num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            dec_in = targets[:, :-1]
            dec_out = targets[:, 1:]
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)

            outputs = model(inputs, dec_in, tgt_mask=tgt_mask)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)),
                             dec_out.reshape(-1))
            acc = compute_accuracy(outputs, dec_out)

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def main():
    parser = argparse.ArgumentParser(description='Train addition transformer')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--d-model', type=int, default=128, help='Model dimension')
    parser.add_argument('--num-heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of encoder/decoder layers')
    parser.add_argument('--d-ff', type=int, default=512, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size
    )

    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout
    ).to(args.device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                     patience=3, verbose=True)
    # ignore_index=PAD(=0) 与数据保持一致
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_val_acc = -1
    training_history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"Starting training for {args.epochs} epochs...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, args.device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")

        training_history['train_loss'].append(train_loss)
        training_history['train_acc'].append(train_acc)
        training_history['val_loss'].append(val_loss)
        training_history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"Saved best model with validation accuracy: {val_acc:.2%}")

    model.load_state_dict(torch.load(output_dir / 'best_model.pth'))
    test_loss, test_acc = evaluate(model, test_loader, criterion, args.device)
    print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.2%}")

    training_history['test_loss'] = test_loss
    training_history['test_acc'] = test_acc
    with open(output_dir / 'training_log.json', 'w') as f:
        json.dump(training_history, f, indent=2)

    print(f"\nTraining complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
