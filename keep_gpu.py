import torch
import time
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, required=True)
parser.add_argument("--sleep", type=float, default=0.05)
parser.add_argument("--size", type=int, default=8192)
args = parser.parse_args()

torch.cuda.set_device(args.gpu)
device = f"cuda:{args.gpu}"


print(f"Running on GPU {args.gpu}, device={device}")

a = torch.randn(args.size, args.size, device=device)
b = torch.randn(args.size, args.size, device=device)

while True:
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    time.sleep(args.sleep)