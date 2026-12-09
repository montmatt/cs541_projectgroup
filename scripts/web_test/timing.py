"""Inference cost per ball on this machine: wall time (batch 16, after warm-up) and stored size, for the
small AE, the trained ViTMAE (4 masked passes) and PatchCore (bank from score_patchcore.py).

uv run --with anomalib==2.8.0 --with timm --with torchvision scripts/web_test/timing.py
"""
import importlib.util
import time

import torch

from golf.common import ROOT
from golf.dataset import web_test
from golf.metrics import get_device

CK = ROOT / "checkpoints"


def timed(fn, x, reps=5):
    fn(x)  # warm-up
    sync = torch.mps.synchronize if x.device.type == "mps" else torch.cuda.synchronize if x.is_cuda else (lambda: None)
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn(x)
    sync()
    return (time.perf_counter() - t) / reps / len(x) * 1000  # ms per ball


def mb(n_params, bytes_per=4):
    return n_params * bytes_per / 2**20


@torch.no_grad()
def main():
    dev = get_device()
    web = web_test()
    x = torch.stack([web[i][0] for i in range(16)]).to(dev)
    spec = importlib.util.spec_from_file_location("sm", ROOT / "scripts" / "web_test" / "score_models.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)

    ae = sm.small_ae().to(dev).eval()
    print(f"small AE   {timed(ae, x):6.1f} ms/ball  weights {mb(sum(p.numel() for p in ae.parameters())):6.0f} MB")
    del ae

    from golf.vitmae import load_trained
    mae = load_trained(CK / "mae_causal_d8_pretrained_ep100.pt").to(dev).eval()
    print(f"ViTMAE     {timed(mae, x):6.1f} ms/ball  weights {mb(sum(p.numel() for p in mae.parameters())):6.0f} MB")
    del mae

    from anomalib.models.image.patchcore.lightning_model import Patchcore
    pc = Patchcore(coreset_sampling_ratio=0.01, num_neighbors=9,
                   pre_processor=Patchcore.configure_pre_processor(image_size=(256, 256)),
                   post_processor=False, evaluator=False, visualizer=False)
    model, transform = pc.model.to(dev).eval(), pc.pre_processor.transform
    model.memory_bank = torch.load(CK / "patchcore_bank.pt").float().to(dev)
    run = lambda t: model(transform(t.expand(-1, 3, -1, -1)))
    backbone = sum(p.numel() for p in model.feature_extractor.parameters())
    print(f"PatchCore  {timed(run, x):6.1f} ms/ball  backbone {mb(backbone):6.0f} MB  "
          f"bank {tuple(model.memory_bank.shape)} = {mb(model.memory_bank.numel()):.0f} MB fp32")


if __name__ == "__main__":
    main()
