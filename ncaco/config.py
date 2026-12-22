"""Shared command-line settings for training and evaluation."""
import argparse
from pathlib import Path

import torch
import yaml

from ncaco import maxcut, mds, mis


def config(name):
    with open(Path('configs') / f'{name}.yaml') as stream:
        return yaml.safe_load(stream)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('benchmark', choices=config('benchmarks'))
    p.add_argument('--seed', type=int, default=123, help='Dataset seed for selecting the split and checkpoint')
    p.add_argument('--device', choices=['cpu', 'cuda', 'mps'],
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def setup(benchmark):
    settings = config('benchmarks')[benchmark]
    problem = {'maxcut': maxcut, 'mds': mds, 'mis': mis}[settings['problem']]
    return settings, problem
