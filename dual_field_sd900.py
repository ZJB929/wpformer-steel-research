# -*- coding: utf-8 -*-
"""在共享骨干的空间场与语义场上，比较原位恢复弱边、无条件恢复及错位证据。"""
import csv
import sys
import numpy as np
from dual_field_screen import HERE, OUTPUTS, evaluate, labels, f1

REVIEW = HERE.parent/'WPFormer-architecture-review'
sys.path.insert(0,str(REVIEW))
from steel_holdout import dataset, truth, resize, torch
from torch import nn


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    ck = torch.load(REVIEW/'spatial_baseline.pth',map_location='cpu',weights_only=True)
    net=nn.Sequential(nn.Conv2d(65,24,3,padding=1),nn.GroupNorm(4,24),nn.ReLU(),nn.Conv2d(24,1,3,padding=1)).eval()
    net.load_state_dict(ck['weights'])
    t=ck['threshold']
    offsets=(0,.05,.10,.20)
    records=[]
    for fold,group,path in dataset():
        if fold=='train':
            continue
        with np.load(OUTPUTS/'sd900_saddle_d1_48'/(path.stem+'.npz')) as d:
            feat=torch.from_numpy(d['f']).permute(2,0,1).float()
            raw=torch.from_numpy(d['z']).reshape(1,1,48,48).float()
            x=torch.cat((feat,(raw[0].clamp(-30,30)/10)),0)[None].half().float()
        g=labels(truth(path))
        p=resize(net((x-ck['mean'])/ck['std']),g.shape).sigmoid()[0,0].numpy()
        z=resize(raw,g.shape)[0,0].numpy()
        core=p>=t
        witness=z>=np.quantile(z,.8)
        for name,gate in [('aligned',witness),('shift',np.roll(witness,g.shape[1]//2,axis=1)),('self',p>=np.quantile(p,.8)),('all',np.ones_like(core))]:
            for gap in offsets:
                support=core | (gate & (p>=t-gap))
                records.append((fold,group,path.name,name,gap,*evaluate(support,core,g)))
    with (HERE/'dual_field_sd900.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['fold','group','image','method','gap','tp','pred','gt'])
        w.writerows(records)
    for name in ('aligned','shift','self','all'):
        def total(fold,gap):
            return np.sum([r[5:] for r in records if r[0]==fold and r[3:5]==(name,gap)],axis=0)
        gap=max(offsets,key=lambda v:f1(total('cal',v)))
        print(name,gap,total('test',gap),f1(total('test',gap)),flush=True)
    print('fixed',total('test',0),f1(total('test',0)))

if __name__=='__main__':
    main()
