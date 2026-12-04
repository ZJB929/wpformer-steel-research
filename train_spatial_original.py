# -*- coding: utf-8 -*-
"""在冻结 d1 和原始分数上训练常规全图卷积读出，建立钢带域内空间对照。"""
import csv
from pathlib import Path

from steel_holdout import HERE, counts, cv2, dataset, f1, F, np, probe, resize, torch, truth
from torch import nn


def main():
    torch.manual_seed(20261125)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cache = HERE.parents[1] / 'outputs/sd900_saddle_d1_48'
    rows = dataset()
    assert all((cache/(p.stem+'.npz')).exists() for _,_,p in rows)
    xx,yy=[],[]
    for _,_,p in rows:
        with np.load(cache/(p.stem+'.npz')) as a:
            f=torch.from_numpy(a['f'].copy()).permute(2,0,1).float()
            z=torch.from_numpy(a['z'].copy()).view(1,48,48).float().clamp(-30,30)/10
            xx.append(torch.cat((f,z),0).half())
        yy.append(torch.from_numpy(cv2.resize(truth(p).astype('float32'),(48,48),
                                             interpolation=cv2.INTER_AREA))[None])
    xx=torch.stack(xx); yy=torch.stack(yy)
    idx=[i for i,row in enumerate(rows) if row[0]=='train']
    means=xx[idx].float().mean((0,2,3)).view(1,-1,1,1).cuda()
    scale=xx[idx].float().std((0,2,3)).view(1,-1,1,1).clamp_min(1e-4).cuda()
    net=nn.Sequential(nn.Conv2d(65,24,3,padding=1),nn.GroupNorm(4,24),nn.ReLU(),
                      nn.Conv2d(24,1,3,padding=1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    def pred(ids):
        return net((xx[ids].cuda().float()-means)/scale)
    for epoch in range(12):
        for batch in torch.tensor(idx)[torch.randperm(len(idx))].split(8):
            y=yy[batch].cuda()
            p=pred(batch)
            prob=p.sigmoid()
            dice=(2*(prob*y).sum((2,3))+1)/((prob+y).sum((2,3))+1)
            loss=F.binary_cross_entropy_with_logits(p,y)+1-dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    thresholds=np.arange(.05,1,.05)
    hist=np.zeros((len(thresholds),3),dtype=np.int64)
    with torch.inference_mode(), (HERE/'spatial_baseline.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['image','source','threshold','ap','tp','pred','gt'])
        for split in ('cal','test'):
            for i,(fold,group,path) in enumerate(rows):
                if fold!=split:
                    continue
                y=truth(path)
                z=resize(pred([i]),y.shape).sigmoid()[0,0].cpu().numpy()
                if split=='cal':
                    for j,t in enumerate(thresholds):
                        hist[j]+=counts(z,y,t)
                else:
                    writer.writerow([path.name,group,t0,probe.average_precision_score(y.ravel(),z.ravel()),
                                     *counts(z,y,t0)])
            if split=='cal':
                t0=thresholds[max(range(len(hist)),key=lambda j:(f1(hist[j]),-abs(thresholds[j]-.5)))]
    torch.save(dict(weights=net.state_dict(),mean=means.cpu(),std=scale.cpu(),threshold=float(t0)),
               HERE/'spatial_baseline.pth')
    print('Saved 180 holdout predictions and baseline weights.')


if __name__ == '__main__':
    main()
