"""Fine-tune TinyStories-8M into the wrestler's decision model.

    .venv/bin/python scripts/train_brain.py                # holdout run: train on 80 %, score the other 20 %
    .venv/bin/python scripts/train_brain.py --final        # train on every prompt, save to checkpoints/brain-wrestling

Data: every possible situation (policy.all_features, 2400 prompts), labelled by the
hand-written rule (policy.rule_policy). Loss: cross-entropy over the five action-token logits.
"""

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'controllers' / 'participant'))
from brain import DEFAULT_CKPT, Brain  # noqa: E402
from policy import ACTIONS, all_features, render, rule_policy  # noqa: E402

BASE_MODEL = 'roneneldan/TinyStories-8M'


def action_ids(tok):
    return torch.tensor([tok.encode(' ' + a)[0] for a in ACTIONS])


def action_logits(model, enc, ids):
    """Logits of the action tokens at each sequence's last real position, shape (B, len(ACTIONS))."""
    hidden = model.base_model(**enc).last_hidden_state                   # (B, T, H)
    last = enc['attention_mask'].sum(1) - 1                               # right padding
    h = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
    head = model.get_output_embeddings()
    logits = h @ head.weight[ids].T
    if getattr(head, 'bias', None) is not None:
        logits = logits + head.bias[ids]
    return logits


@torch.no_grad()
def check_numpy_brain(model, tok, ids, path):
    """The controller runs the model with NumPy (brain.Brain); it must agree with PyTorch on every prompt."""
    model.eval()
    brain = Brain(path)
    feats = list(all_features())
    worst, same = 0.0, 0
    for i in range(0, len(feats), 128):
        chunk = feats[i:i + 128]
        enc = tok([render(f) for f in chunk], return_tensors='pt', padding=True)
        ref = action_logits(model, enc, ids).numpy()
        for f, r in zip(chunk, ref):
            mine = brain.action_logits(brain.tok.encode(render(f)).ids)
            worst = max(worst, float(abs(mine - r).max()))
            same += int(mine.argmax() == r.argmax())
    print(f'NumPy forward pass vs PyTorch: same action on {same}/{len(feats)} prompts, '
          f'largest logit difference {worst:.2e}')
    return same == len(feats), worst


def dataset():
    return [(render(f), ACTIONS.index(rule_policy(f))) for f in all_features()]


@torch.no_grad()
def accuracy(model, tok, ids, data, bs=128):
    model.eval()
    correct = 0
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        enc = tok([p for p, _ in chunk], return_tensors='pt', padding=True)
        pred = action_logits(model, enc, ids).argmax(-1)
        correct += sum(int(p == y) for p, (_, y) in zip(pred.tolist(), chunk))
    return correct / len(data)


def train(model, tok, ids, data, epochs, bs, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(data) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    rng = random.Random(0)
    for epoch in range(epochs):
        model.train()
        rng.shuffle(data)
        losses = []
        for i in range(0, len(data), bs):
            chunk = data[i:i + bs]
            enc = tok([p for p, _ in chunk], return_tensors='pt', padding=True)
            y = torch.tensor([label for _, label in chunk])
            loss = torch.nn.functional.cross_entropy(action_logits(model, enc, ids), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f'epoch {epoch + 1}/{epochs}: loss {sum(losses) / len(losses):.4f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='train on every prompt and save the model')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--out', default=str(DEFAULT_CKPT))
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    ids = action_ids(tok)

    data = dataset()
    print(f'{len(data)} prompts; labels {dict(Counter(ACTIONS[y] for _, y in data))}')
    print('example:', data[0][0], '->', ACTIONS[data[0][1]])
    random.Random(1).shuffle(data)
    if args.final:
        train_set, test_set = list(data), data
    else:
        cut = int(len(data) * 0.8)
        train_set, test_set = data[:cut], data[cut:]

    before = accuracy(model, tok, ids, test_set)
    print(f'untrained TinyStories-8M: {before:.3f} agreement with the rule on {len(test_set)} prompts')
    start = time.time()
    train(model, tok, ids, train_set, args.epochs, args.bs, args.lr)
    after = accuracy(model, tok, ids, test_set)
    label = 'all prompts' if args.final else 'held-out prompts (never trained on)'
    print(f'fine-tuned: {after:.4f} agreement with the rule on {len(test_set)} {label} '
          f'[{time.time() - start:.0f} s training]')

    info = {'base_model': BASE_MODEL, 'final': args.final, 'train_prompts': len(train_set),
            'test_prompts': len(test_set), 'epochs': args.epochs, 'batch_size': args.bs, 'lr': args.lr,
            'accuracy_before': before, 'accuracy_after': after, 'seconds': round(time.time() - start)}
    if args.final:
        out = Path(args.out)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        print('saved', out)
        info['numpy_matches_torch'], info['numpy_max_logit_diff'] = check_numpy_brain(model, tok, ids, out)
        (out / 'train_info.json').write_text(json.dumps(info, indent=1) + '\n')
    else:
        (ROOT / 'runs').mkdir(exist_ok=True)
        (ROOT / 'runs' / 'brain_holdout.json').write_text(json.dumps(info, indent=1) + '\n')


if __name__ == '__main__':
    main()
