# -*- coding: utf-8 -*-
"""原位修改传播边：强前景保持可达，弱分数带按第二证据保留。"""
import csv
import numpy as np
from dual_field_screen import BASE, OTHER, HERE, evaluate, f1, labels

def main():
    counts = {}
    grid = [(lo,hi) for lo in (.8,.9,.95,.98) for hi in (.95,.98,.99,.995)]
    for path in sorted(BASE.glob('*.npz')):
        with np.load(path) as a, np.load(OTHER/path.name) as b:
            x,y = a['z'], b['z']
            assert np.array_equal(a['gt'],b['gt'])
            gt = labels(a['gt'])
        for name, witness in [('aligned', x), ('shift', np.roll(x, x.shape[1]//2, axis=1)), ('self',y)]:
            gates = []
            for lo,hi in grid:
                weak = y >= np.quantile(y,lo)
                strong = y >= np.quantile(y,hi)
                # 尺寸及运算一致；弱带仅在另一证据超过本图中位数时可通行。
                support = weak & (strong | (witness >= np.median(witness)))
                gates.append(evaluate(support,strong,gt))
            counts[path.stem,name] = np.array(gates)
    imgs = sorted({i for i,_ in counts})
    with (HERE/'dual_field_bridge.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['source','method','support_q','core_q','tp','pred','gt'])
        for group in sorted({i.split('__')[0] for i in imgs}):
            for name in ('aligned','shift','self'):
                fit=sum(counts[i,name] for i in imgs if i.split('__')[0]!=group)
                test=sum(counts[i,name] for i in imgs if i.split('__')[0]==group)
                j=max(range(len(grid)),key=lambda k:f1(fit[k]))
                w.writerow([group,name,*grid[j],*test[j]])

if __name__=='__main__':
    main()
