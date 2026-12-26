"""Test terminal token elimination against the exact trained score contract.

Both feature graphs go through the same script/save/load path. Changes to
a few FP16 bits can affect a quantized key. This is a falsification test,
not an authorization to replace the production scorer.
"""
import argparse
import io
import json
import os
from pathlib import Path

import torch
from torch import nn

from tools.cube555.export import Features
from tools.cube555.models import load_model


class TerminalFFN(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm1, self.attn = block.norm1, block.attn
        self.norm2, self.ff = block.norm2, block.ff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x[:, :1].contiguous()
        return x + self.ff(self.norm2(x))


def exported(model, device):
    data = io.BytesIO()
    torch.jit.save(torch.jit.script(Features(model).eval()), data)
    data.seek(0)
    return torch.jit.load(data, map_location=device).eval()


def head(model, device):
    weight = model.q_head.weight.detach().T.contiguous().to(device).float()
    bias = model.q_head.bias.detach().to(device).float()
    return lambda features: features.float() @ weight + bias


def keys(q, other):
    scores = (q * 0.8).add_(other, alpha=0.2)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite blended score")
    return torch.round(torch.clamp(scores, 0.0, 300.0) * 1024).int()


def inputs(root, batch, world):
    import multigpubeamsearch as beam

    info_path = next((root / "inputs").rglob("puzzle_info.json"))
    with info_path.open(encoding="utf-8") as f:
        moves = torch.tensor(list(json.load(f)["generators"].values()), dtype=torch.long)
    csv = next(p for p in (root / "inputs").rglob("test.csv") if p.parent.name == "competition")
    starts = beam.read_states(csv, id_column="initial_state_id", state_column="initial_state")
    start = starts[1020] if 1020 in starts else starts["1020"]
    root_row = torch.tensor([list(map(int, start))], dtype=torch.uint8)
    rows = root_row
    while len(rows) < world * batch:
        old = len(rows)
        rows = torch.unique(rows[:, moves].reshape(-1, rows.size(1)), dim=0)
        if len(rows) <= old:
            raise ValueError("fixture did not produce enough distinct states")
    return info_path.parent, root_row, rows[:world * batch].contiguous(), len(moves)


def probe(rank, directory, model_dir, root_row, rows, degree, world):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    layout = json.loads((model_dir / "piece_layout_555.json").read_text(encoding="utf-8"))
    tr, _ = load_model(model_dir / "q555_f1_bell2k.pt", layout)
    mlp, _ = load_model(model_dir / "q555_2k_BEST.pt", layout)
    tr.half().eval()
    mlp.half().eval()
    original = exported(tr, device)
    tr.blocks[-1] = TerminalFFN(tr.blocks[-1]).eval()
    reduced = exported(tr, device)
    residual = exported(mlp, device)
    q_tr, q_mlp = head(tr, device), head(mlp, device)
    states = rows[rank::world].contiguous().to(device)
    batch = len(states)
    results = []
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        for count in sorted({1, degree, batch - 1, batch}):
            x = root_row.to(device) if count == 1 else states[:count]
            a, b = original(x), reduced(x)
            if a.dtype != torch.float16 or a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("feature ABI changed")
            other = q_mlp(residual(x))
            ka, kb = keys(q_tr(a), other), keys(q_tr(b), other)
            different = a.view(torch.int16) != b.view(torch.int16)
            changed = ka != kb
            result = dict(rank=rank, parents=count, feature_elements=a.numel(),
                          feature_differences=int(different.sum()), score_keys=ka.numel(),
                          key_differences=int(changed.sum()), parents_with_changed_keys=int(changed.any(1).sum()),
                          max_abs_key_delta=int((ka - kb).abs().max()))
            if result["feature_differences"] or result["key_differences"]:
                # Distinguish a shape-dependent change from unstable execution.
                a2, b2 = original(x), reduced(x)
                result["repeat_feature_differences"] = [
                    int((z.view(torch.int16) != again.view(torch.int16)).sum())
                    for z, again in ((a, a2), (b, b2))]
                result["repeat_key_differences"] = [
                    int((k != keys(q_tr(again), other)).sum())
                    for k, again in ((ka, a2), (kb, b2))]
            results.append(result)
        if all(not r["feature_differences"] and not r["key_differences"] for r in results):
            events = []
            for name, net in (("full", original), ("cls", reduced), ("cls", reduced), ("full", original)):
                first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                first.record()
                net(states)
                last.record()
                events.append((name, first, last))
            torch.cuda.synchronize()
            results[-1]["feature_ms"] = [[n, a.elapsed_time(b)] for n, a, b in events]
    (directory / f"rank-{rank}.json").write_text(json.dumps(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    world = torch.cuda.device_count()
    if world <= 0:
        raise ValueError("requires a CUDA device")
    directory = args.root / "test_results" / "owner"
    directory.mkdir(parents=True, exist_ok=True)
    data = inputs(args.root, args.batch, world)
    if args.batch <= data[-1]:
        raise ValueError("use an admitted full batch larger than the move count")
    torch.multiprocessing.spawn(probe, args=(directory, *data, world), nprocs=world, join=True)
    results = [r for i in range(world) for r in json.loads((directory / f"rank-{i}.json").read_text())]
    report = dict(status="passed", source_sha=os.environ["SOURCE_SHA"], batch=args.batch,
                  feature_equal=all(not r["feature_differences"] for r in results),
                  key_equal=all(not r["key_differences"] for r in results), rows=results)
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
