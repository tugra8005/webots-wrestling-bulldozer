"""Language-model decision maker (same design as MazePilot's brain).

TinyStories-8M (roneneldan/TinyStories-8M, a GPT-Neo model with 19.7M parameters) fine-tuned
on this robot's situations by scripts/train_brain.py. One forward pass over the prompt from
policy.render(); the logits of the five action tokens at the last position become a probability
distribution over policy.ACTIONS. No text is generated, so the answer is always a valid action.

The forward pass is written in NumPy, so the controller needs neither PyTorch nor transformers:
importing those took about 5 s, during which the robot stood still (the world does not wait for
the controller). The weights are the fine-tuned checkpoint itself; scripts/train_brain.py checks
that this forward pass and the PyTorch model give the same answers on every prompt.

The prompts are discrete (policy.all_features), so each answer is cached the first time a
prompt is seen; later decisions in the same situation reuse the model's own earlier answer.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from policy import ACTIONS, render

DEFAULT_CKPT = Path(__file__).resolve().parent.parent.parent / 'checkpoints' / 'brain-wrestling'


def checkpoint_path(path=None):
    return Path(path or os.environ.get('WRESTLER_BRAIN', DEFAULT_CKPT))


def available(path=None):
    return (checkpoint_path(path) / 'model.safetensors').is_file()


def layer_norm(x, weight, bias, eps):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def gelu_new(x):
    # x * x * x, not x ** 3: NumPy's general power is about 100 times slower here
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x * x * x))))


class Brain:
    def __init__(self, path=None):
        path = checkpoint_path(path)
        config = json.loads((path / 'config.json').read_text())
        self.w = load_file(str(path / 'model.safetensors'))
        self.tok = Tokenizer.from_file(str(path / 'tokenizer.json'))
        self.layers = config['num_layers']
        self.heads = config['num_heads']
        self.eps = config['layer_norm_epsilon']
        self.window = config['window_size']
        self.kinds = config['attention_layers']   # 'global' or 'local' per layer
        wte = self.w['transformer.wte.weight']
        ids = [self.tok.encode(' ' + a).ids[0] for a in ACTIONS]
        self.action_rows = wte[ids]               # output head is tied to the token embeddings
        self.cache = {}
        self.calls = 0

    def action_logits(self, token_ids):
        """GPT-Neo forward pass for one prompt; logits of the action tokens at the last position."""
        w, T = self.w, len(token_ids)
        h = w['transformer.wte.weight'][token_ids] + w['transformer.wpe.weight'][:T]
        causal = np.tril(np.ones((T, T), dtype=bool))
        local = causal & (np.arange(T)[:, None] - np.arange(T)[None, :] < self.window)
        hd = h.shape[1] // self.heads
        for i in range(self.layers):
            p = f'transformer.h.{i}.'
            x = layer_norm(h, w[p + 'ln_1.weight'], w[p + 'ln_1.bias'], self.eps)
            a = p + 'attn.attention.'
            q = (x @ w[a + 'q_proj.weight'].T).reshape(T, self.heads, hd).transpose(1, 0, 2)
            k = (x @ w[a + 'k_proj.weight'].T).reshape(T, self.heads, hd).transpose(1, 0, 2)
            v = (x @ w[a + 'v_proj.weight'].T).reshape(T, self.heads, hd).transpose(1, 0, 2)
            scores = q @ k.transpose(0, 2, 1)     # GPT-Neo does not scale by sqrt(head size)
            mask = local if self.kinds[i] == 'local' else causal
            scores = np.where(mask, scores, np.finfo(np.float32).min)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            out = (scores @ v).transpose(1, 0, 2).reshape(T, -1)
            h = h + out @ w[a + 'out_proj.weight'].T + w[a + 'out_proj.bias']
            x = layer_norm(h, w[p + 'ln_2.weight'], w[p + 'ln_2.bias'], self.eps)
            x = gelu_new(x @ w[p + 'mlp.c_fc.weight'].T + w[p + 'mlp.c_fc.bias'])
            h = h + x @ w[p + 'mlp.c_proj.weight'].T + w[p + 'mlp.c_proj.bias']
        last = layer_norm(h[-1], w['transformer.ln_f.weight'], w['transformer.ln_f.bias'], self.eps)
        return self.action_rows @ last

    def probs(self, features):
        """Probability of each action, as a dict, for one situation."""
        prompt = render(features)
        if prompt not in self.cache:
            self.calls += 1
            logits = self.action_logits(self.tok.encode(prompt).ids)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            self.cache[prompt] = dict(zip(ACTIONS, p.tolist()))
        return self.cache[prompt]

    def decide(self, features):
        p = self.probs(features)
        return max(p, key=p.get), p
