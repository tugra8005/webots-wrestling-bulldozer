"""Fine-tune TinyStories-8M into the wrestler's decision model.

    .venv/bin/python scripts/train_brain.py                              # from the base model
    .venv/bin/python scripts/train_brain.py --base checkpoints/brain-v0.2  # continue from an earlier model

Data: the situations the robot can describe (policy.all_features), labelled by the rule corrected with
what worked in recorded games (policy.learned_policy with results/lessons.json). One situation in five is
never trained on; the score on those shows how well the model generalises. The saved
model is the one that was tested. Loss: cross-entropy over the action-token logits.

Writes the model to checkpoints/brain-wrestling and the scores to results/brain_eval.json.
"""

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'controllers' / 'participant'))
from brain import DEFAULT_CKPT, Brain  # noqa: E402
from policy import ACTIONS, all_features, learned_policy, render, rule_policy  # noqa: E402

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


def dataset(lessons):
    """(prompt, teacher's action, whether the games changed the rule here) for every situation."""
    rows = []
    for f in all_features():
        action = learned_policy(f, lessons)
        rows.append((render(f), ACTIONS.index(action), action != rule_policy(f)))
    return rows


@torch.no_grad()
def accuracy(model, tok, ids, data, bs=128):
    model.eval()
    correct = 0
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        enc = tok([p for p, _, _ in chunk], return_tensors='pt', padding=True)
        pred = action_logits(model, enc, ids).argmax(-1)
        correct += sum(int(p == y) for p, (_, y, _) in zip(pred.tolist(), chunk))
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
            enc = tok([p for p, _, _ in chunk], return_tensors='pt', padding=True)
            y = torch.tensor([label for _, label, _ in chunk])
            loss = torch.nn.functional.cross_entropy(action_logits(model, enc, ids), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f'epoch {epoch + 1}/{epochs}: loss {sum(losses) / len(losses):.4f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE_MODEL, help='model to start from: a Hugging Face name or a folder')
    ap.add_argument('--epochs', type=int, default=14)
    ap.add_argument('--repeat', type=int, default=5, help='show situations where games changed the rule this often')
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--lessons', default=str(ROOT / 'results' / 'lessons.json'))
    ap.add_argument('--out', default=str(DEFAULT_CKPT))
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base)
    ids = action_ids(tok)

    data = dataset(json.loads(Path(args.lessons).read_text())['lessons'])
    changed = sum(row[2] for row in data)
    print(f'{len(data)} prompts, {changed} where games changed the rule; labels '
          f'{dict(Counter(ACTIONS[y] for _, y, _ in data))}')
    print('example:', data[0][0], '->', ACTIONS[data[0][1]])
    random.Random(1).shuffle(data)
    cut = int(len(data) * 0.8)
    train_set, test_set = data[:cut], data[cut:]
    test_changed = [row for row in test_set if row[2]]

    before = accuracy(model, tok, ids, test_set)
    print(f'before training: {before:.3f} agreement with the teacher on {len(test_set)} held-out prompts')
    start = time.time()
    # few situations differ from the rule; shown once each, the model learned the rule and missed them
    shown = train_set + [row for row in train_set if row[2]] * (args.repeat - 1)
    train(model, tok, ids, shown, args.epochs, args.bs, args.lr)
    seconds = round(time.time() - start)
    after = accuracy(model, tok, ids, test_set)
    after_changed = accuracy(model, tok, ids, test_changed) if test_changed else None
    print(f'fine-tuned: {after:.4f} on the held-out prompts (never trained on) [{seconds} s training]')
    if test_changed:
        print(f'            {after_changed:.4f} on the {len(test_changed)} of them where games changed the rule')

    out = Path(args.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    same, worst = check_numpy_brain(model, tok, ids, out)
    info = {'base_model': str(args.base), 'prompts': len(data), 'prompts_changed_by_games': changed,
            'train_prompts': len(train_set), 'held_out_prompts': len(test_set), 'epochs': args.epochs, 'repeat_changed': args.repeat,
            'batch_size': args.bs, 'lr': args.lr, 'held_out_accuracy_before': round(before, 4),
            'held_out_accuracy_after': round(after, 4), 'held_out_changed_prompts': len(test_changed),
            'held_out_changed_accuracy': after_changed and round(after_changed, 4),
            'train_seconds': seconds, 'numpy_matches_torch': same, 'numpy_max_logit_diff': worst}
    for path in (out / 'train_info.json', ROOT / 'results' / 'brain_eval.json'):
        path.write_text(json.dumps(info, indent=1) + '\n')
    print('saved', out)


if __name__ == '__main__':
    main()
