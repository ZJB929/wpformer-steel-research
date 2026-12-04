# -*- coding: utf-8 -*-
"""从 WPFormer 冻结特征缓存导出缺陷掩膜。"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


@torch.inference_mode()
def predict(features, logits, shape):
    checkpoint = torch.load(Path(__file__).with_name("spatial_baseline.pth"),
                            map_location="cpu", weights_only=True)
    head = nn.Sequential(nn.Conv2d(65, 24, 3, padding=1), nn.GroupNorm(4, 24),
                         nn.ReLU(), nn.Conv2d(24, 1, 3, padding=1))
    head.load_state_dict(checkpoint["weights"])
    f = torch.as_tensor(features).float().permute(2, 0, 1)
    z = torch.as_tensor(logits).float().reshape(1, 48, 48).clamp(-30, 30) / 10
    x = torch.cat((f, z))[None].half().float()
    score = head.eval()((x - checkpoint["mean"]) / checkpoint["std"])
    prob = nn.functional.interpolate(score, size=shape, mode="bilinear",
                                     align_corners=False).sigmoid()[0, 0].numpy()
    high = checkpoint["threshold"]
    _, regions = cv2.connectedComponents((prob >= high - 0.20).astype("uint8"), connectivity=8)
    marked = np.unique(regions[prob >= high])
    return np.isin(regions, marked[marked > 0]).astype("uint8") * 255


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache")
    parser.add_argument("output")
    parser.add_argument("--shape", type=int, nargs=2, required=True, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    with np.load(args.cache) as data:
        mask = predict(data["f"], data["z"], tuple(args.shape))
    if not cv2.imwrite(args.output, mask):
        raise OSError(args.output)
