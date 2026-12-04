# -*- coding: utf-8 -*-
"""同一批冻结图的完整树审计，以及两种证据分别控制种子与生长的留一来源筛查。"""
import csv
import ctypes
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / 'outputs'
BASE = OUTPUTS / 'wpformer_region_logits_v1'
OTHER = OUTPUTS / 'wpformer_region_logits_v1_crack'
exact = ctypes.CDLL(str(OUTPUTS / 'sd900_crack_wpformer384/exact_level_tree.dll')).tree_iou
ptr = np.ctypeslib.ndpointer
exact.argtypes = [ptr(np.float32, flags='C_CONTIGUOUS'), ptr(np.int32, flags='C_CONTIGUOUS'),
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr(np.float64, flags='C_CONTIGUOUS')]
exact.restype = None


def labels(binary):
    return cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)[1]


def evaluate(support, core, truth):
    parts = labels(support)
    keep = np.unique(parts[core])
    keep = keep[keep > 0]
    n = int(parts.max()) + 1
    m = int(truth.max()) + 1
    joint = np.bincount((truth*n + parts).ravel(), minlength=m*n).reshape(m, n)
    inter = joint[1:, keep]
    edges = 3*inter >= joint.sum(0)[keep] + joint.sum(1)[1:, None]
    i, j = linear_sum_assignment(edges.astype(int), maximize=True)
    return [int(edges[i, j].sum()), len(keep), m-1]


def f1(counts):
    return 2*counts[0]/max(1, counts[1]+counts[2])


def main():
    cv2.setNumThreads(1)
    grid = [(q, r) for q in (.80,.90,.95,.98) for r in (.95,.98,.99,.995)]
    counts = {}
    with (HERE/'dual_field_exact.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image','component','steel','crack'])
        for path in sorted(BASE.glob('*.npz')):
            with np.load(path) as a, np.load(OTHER/path.name) as b:
                assert np.array_equal(a['gt'], b['gt'])
                truth = labels(a['gt'])
                fields = [np.ascontiguousarray(d['z'], dtype=np.float32) for d in (a,b)]
            best = []
            for field in fields:
                out = np.zeros(int(truth.max()))
                exact(field, truth, *field.shape, len(out), out)
                best.append(out)
            for i, pair in enumerate(zip(*best),1):
                writer.writerow([path.stem,i,*pair])
            # 统一线性归一化后等权平均；单图仿射变换保持每个场自身的阈值树。
            x,y = [(f-f.mean())/max(f.std(),1e-6) for f in fields]
            avg = (x+y)/2
            for name, support, core in [('steel',x,x),('crack',y,y),('mean',avg,avg),
                                        ('steel_support',x,y),('crack_support',y,x),
                                        ('consensus_core',avg,np.minimum(x,y))]:
                sq = {q:support >= np.quantile(support,q) for q,_ in set(grid)}
                cq = {r:core >= np.quantile(core,r) for _,r in set(grid)}
                counts[path.stem,name] = np.array([evaluate(sq[q],cq[r],truth) for q,r in grid])
    images = sorted({img for img,_ in counts})
    with (HERE/'dual_field_loso.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['source','method','support_q','core_q','tp','pred','gt'])
        for group in sorted({img.split('__')[0] for img in images}):
            for name in sorted({name for _,name in counts}):
                fit = sum(counts[img,name] for img in images if img.split('__')[0]!=group)
                test = sum(counts[img,name] for img in images if img.split('__')[0]==group)
                k = max(range(len(grid)), key=lambda j:f1(fit[j]))
                writer.writerow([group,name,*grid[k],*test[k]])


if __name__ == '__main__':
    main()
