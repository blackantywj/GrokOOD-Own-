"""Paired, balanced feature geometry and projection-head intervention diagnostic."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from finalize_vehicle_common_bias import image_split, balanced_sample, fit_logistic, evaluate_probe

SEEDS=[3407,3419,3433,3449,3463,3479,3491,3511,3527,3541]
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def geometry(x,y):
    x=unit(x.astype(np.float64)); mean=x.mean(0); c=x-mean
    centers=np.stack([x[y==k].mean(0) for k in range(10)])
    residual=x-centers[y]; B=centers-mean
    result={}
    for key,z in [('total',c),('within',residual),('between',B)]:
        e=np.linalg.svd(z,compute_uv=False)**2/len(z)
        p=e/e.sum();result[key]=dict(variance=float(e.sum()),participation_rank=float(1/(p@p)),entropy_rank=float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())),rank95=int(np.searchsorted(np.cumsum(p),.95)+1),top1=float(p[0]),spectrum=e[:30].tolist())
    result['between_fraction']=result['between']['variance']/result['total']['variance']
    S=unit(centers)@unit(centers).T
    result['center_cosine']=float(S[np.triu_indices(10,1)].mean())
    result['mean_norm']=float(np.linalg.norm(mean))
    result['norm_raw_mean']=float(np.linalg.norm(x,axis=1).mean())
    result['within_cosine']=float(np.mean([(len(x[y==k])**2*np.sum(centers[k]**2)-len(x[y==k]))/(len(x[y==k])*(len(x[y==k])-1)) for k in range(10)]))
    result['between_cosine']=float((centers@centers.T)[np.triu_indices(10,1)].mean())
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--initialization',required=True);a=p.parse_args()
    torch.set_num_threads(1)
    base=Path(a.base); out=base/'geometry_followup';out.mkdir(exist_ok=True)
    inputs={k:dict(np.load(base/(k+'_prefc.npz'))) for k in ['init','target']}
    for k,d in inputs.items():
        for split in ['train','test']:
            old=np.load(base/(k+'_'+split+'.npz'))
            assert np.array_equal(old['labels'],d[split+'_labels'])
            assert np.array_equal(old['image_ids'],d[split+'_image_ids'])
            assert np.allclose(old['features'],d[split+'_features'],atol=2e-5)
    states={k:torch.load(path,map_location='cpu')['state_dict'] for k,path in [('init',a.initialization),('target',a.checkpoint)]}
    representations={}
    for source,d in inputs.items():
        representations[source+'_shared']={s:unit(d[s+'_prefc']) for s in ['train','test']}
        for head in ['init','target']:
            W=states[head]['roi_head.bbox_head.fc_cls.weight'].float().numpy();b=states[head]['roi_head.bbox_head.fc_cls.bias'].float().numpy()
            key=source+'_shared_'+head+'_head'
            representations[key]={s:unit(d[s+'_prefc']@W.T+b) for s in ['train','test']}
            if source==head:
                for split in ['train','test']:
                    assert np.allclose(representations[key][split],d[split+'_features'],atol=2e-5)
    y=inputs['target']['train_labels'];ids=inputs['target']['train_image_ids'];yt=inputs['target']['test_labels']
    report={'protocol':'Same 10 probe image splits; 50 train RoIs/class, at most 2/class/image. Geometry on L2-normalized features. Projection swap is a frozen intervention, not a retrained model. SD over repeated sample selections is not a confidence interval.','representations':{},'seeds':SEEDS,'initialization':a.initialization,'checkpoint':a.checkpoint}
    selections=[]
    for seed in SEEDS:
        tr,val=image_split(ids,y,seed);sel,_=balanced_sample(ids,y,tr,seed+70000,50,2);selections.append((sel,val))
    np.savez_compressed(out/'selections.npz',**{str(s):v[0] for s,v in zip(SEEDS,selections)})
    for key,features in representations.items():
        runs=[]
        for seed,(sel,val) in zip(SEEDS,selections):
            g=geometry(features['train'][sel],y[sel])
            model,mu,std=fit_logistic(features['train'],y,sel,.01,seed)
            te,_=evaluate_probe(features['test'],yt,model,mu,std)
            va,_=evaluate_probe(features['train'][val],y[val],model,mu,std)
            supported=[0,1,3,5,6,9]
            runs.append(dict(seed=seed,geometry=g,test_ba=te['balanced_accuracy'],validation_ba=va['balanced_accuracy'],test_sixclass_macro_recall=float(np.mean([te['per_class'][k]['recall'] for k in supported]))))
        report['representations'][key]=runs
        print(key,'probe',np.mean([r['test_ba'] for r in runs]),'var',np.mean([r['geometry']['total']['variance'] for r in runs]),'center',np.mean([r['geometry']['center_cosine'] for r in runs]),flush=True)
    # Permuted training labels keep exact balanced class counts; held-out truth untouched.
    control=[];features=representations['target_shared_target_head']
    for seed,(sel,val) in zip(SEEDS,selections):
        yp=y.copy();yp[sel]=np.random.default_rng(seed+99000).permutation(yp[sel])
        model,mu,std=fit_logistic(features['train'],yp,sel,.01,seed)
        te,_=evaluate_probe(features['test'],yt,model,mu,std)
        va,_=evaluate_probe(features['train'][val],y[val],model,mu,std)
        control.append(dict(seed=seed,test_ba=te['balanced_accuracy'],validation_ba=va['balanced_accuracy']))
    report['shuffled_label_control']=control
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Show variance and spectrum separately: a scale-normalized spectrum alone hides contraction.
    colors=['#D55E00','#0072B2']; fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    native=['init_shared_init_head','target_shared_target_head']
    for key,col,label in zip(native,colors,['Initialization','Trained']):
        rs=report['representations'][key]
        mean=lambda fn: np.mean([fn(r) for r in rs],axis=0)
        e=mean(lambda r:r['geometry']['total']['spectrum'])
        axes[0,0].semilogy(np.arange(1,31),e,color=col,label=label)
        axes[0,1].plot(np.arange(1,31),np.cumsum(e)/mean(lambda r:r['geometry']['total']['variance']),color=col,label=label)
    axes[0,0].set(title='Absolute centered variance spectrum (512-D)',xlabel='Principal component',ylabel='Eigenvalue');axes[0,0].legend()
    axes[0,1].set(title='Relative cumulative variance',xlabel='Principal component',ylabel='Fraction',ylim=(0,1.02));axes[0,1].axhline(.95,color='gray',ls=':')
    keys=['init_shared','target_shared','init_shared_init_head','target_shared_target_head','init_shared_target_head','target_shared_init_head']
    labels=['Init shared','Trained shared','Init native','Trained native','Init shared +\ntrained head','Trained shared +\ninit head']
    for ax,fn,title,ylab in [(axes[1,0],lambda r:r['geometry']['total']['variance'],'Where does angular contraction occur?','Total centered variance'),(axes[1,1],lambda r:r['test_ba'],'Balanced linear probe on test5','Balanced accuracy')]:
        vals=[[fn(r) for r in report['representations'][k]] for k in keys]
        ax.bar(range(len(keys)),[np.mean(v) for v in vals],yerr=[np.std(v,ddof=1) for v in vals],color=['#D55E00','#0072B2']*3,capsize=3)
        ax.set(xticks=range(len(keys)),xticklabels=labels,title=title,ylabel=ylab);ax.tick_params(axis='x',labelrotation=35)
        for t in ax.get_xticklabels():t.set_ha('right')
    axes[1,1].axhline(.1,color='gray',ls=':',label='Chance');axes[1,1].legend()
    fig.savefig(out/'geometry_and_head_swap.png',dpi=180);fig.savefig(out/'geometry_and_head_swap.svg');plt.close(fig)
    print('SAVED',out,flush=True)
if __name__=='__main__':main()
