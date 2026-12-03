# Task: cross-layer, downstream-aware weight edits on Qwen3.5-0.8B

You are running experiments for a research idea. Work in stages, stop at each gate, and report numbers honestly, including failures. Do not tune anything on test data.

## 1. Background (read this first)

**The failure.** `Qwen/Qwen3.5-0.8B` with thinking on gets stuck on math problems. It repeats the same line until it runs out of tokens.

**The published fix.** `RikiyaT/Qwen3.5-0.8B-weight-space-programming` is the same model with one edit. Only two tensors differ from the base:
`model.language_model.layers.{15,19}.mlp.down_proj.weight`. In each, 64 columns change and the change is rank-1. Write it as `Delta = u c^T`, where `c` (length 3584) is what the edit reads from the MLP hidden activation `h`, and `u` (length 1024) is what it writes.

**Our earlier finding (CPU sandbox, small sample).** The published fix also acts on normal text and costs accuracy there. A "soft fix" that keeps `u` and re-solves `c` reduces that cost:

| Version | Easy arithmetic, thinking off (300 Q) | Loop test, thinking on (18 starts looping) |
|---|---|---|
| Base | 77.7% | 13 of 18 |
| Published fix | 72.3% | 4 of 18 |
| Soft fix at layers 15 and 19 | 76.7% | 3 of 18 |

**The new idea to test.** Existing forward-only solvers (FWSP, arXiv 2611.34612) solve each layer alone. We want a solver that uses the layers after it:
1. Measure what a write at layer L does to the final output (one extra forward pass, no gradients).
2. Weight the per-layer fit by that downstream harm.
3. Split one edit across several layers in proportion to how cheap each layer is.

## 2. Hard rules

- **Forward passes only** for our method. No backpropagation, no optimiser. Gradient methods are allowed only as clearly labelled baselines.
- **Split by problem.** Fit on TRAIN problems, report on TEST problems. Never fit and report on the same problem.
- **Fix thresholds and pass criteria before running.** They are given below. Do not change them after seeing results.
- **Save everything raw:** generations, per-token scores, seeds, library versions. Commit after each stage.
- **Report every run**, including ones that fail or look bad. If a number disagrees with the table above, say so and investigate; do not hide it.
- If something in this brief turns out to be wrong about the model or the data, stop and report it instead of guessing.

## 3. Model facts (verify them, do not assume)

- Load with `AutoModelForImageTextToText`. The language model is `m.model.language_model`, with 24 layers.
- Hidden size 1024, MLP width 3584, SwiGLU with no bias:
  `h = silu(gate_proj(x)) * up_proj(x)`, `out = down_proj(h)`.
  `x` is the input to `layer.mlp` (use a forward pre-hook to capture it).
- To get hidden states without the huge logits tensor, call `m.model(input_ids=...)` and apply `lm_head` only at the positions you need.
- Sandbox versions were transformers 5.25.0 and torch 2.15.0.
- Prompt: chat template with `enable_thinking=True`, user content =
  `problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."`
- Sampling used by the published evaluation (check the model card): temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, thinking on, long max_tokens.

## 4. Data

- **Problems:** `HuggingFaceH4/MATH-500` (`test.jsonl`, fields `unique_id`, `problem`, `answer`).
- **Published generations:** in the edited model repo under `eval/`: `samples_base_math500.jsonl` and `samples_edited_math500.jsonl` (fields `id`, `text`). There are only 20 each. That is too few.
- **Generate more.** With vLLM or HF generate and the sampling settings above, produce base-model generations for at least 150 MATH problems that are NOT in MATH-500 (use the MATH train split or GSM8K). Cap at 12,000 new tokens each to save time. Split these problems 70/30 into TRAIN and TEST.
- **Labels per token** (same rule as the sandbox, see `common.py`):
  - Loop onset = first line (stripped length > 15) that equals the line 1 to 4 lines earlier, sustained for 5 lines.
  - `healthy`: more than 3,000 characters before onset.
  - `approach`: within 3,000 characters before onset.
  - `loop`: at least 300 characters after onset.
  - Extra healthy text: correct, finished solutions with no loop.
- Also collect healthy tokens from non-math text (a few hundred short general prompts with thinking off), and keep them as a separate group.

## 5. Step 0: reproduce the sandbox results

The sandbox scripts and `results.txt` are included at the end of this file (Appendix). Save each one under its file name, port them to GPU, and reproduce. The published weight change (`delta.npz`) is not included; `getdelta.py` rebuilds it from the two Hugging Face repos. Paths in the scripts point at `/home/claude/gate`; change them to your working directory.
- the arithmetic test (`answers2.py`, `answers4.py`): 300 questions, thinking off, greedy, `max_new_tokens=12`. Expect about 77.7 / 72.3 / 76.7.
- the soft fix build (`mksoft.py`).

**Soft fix formula** (per layer):
```
Delta = u c^T               (SVD of the published change; rank-1)
S     = mean of h h^T over healthy tokens      (3584 x 3584)
m     = mean of h over loop tokens
c'    = solve(S + lam*I, m),   lam = 0.05 * trace(S) / 3584
c'    = c' * mean(c . h on loop) / mean(c' . h on loop)
new change = u c'^T
```
The sandbox fitted this on the same 9 problems it tested on. Refit on TRAIN and report on TEST.

**Gate 0:** if the three arithmetic numbers are off by more than 3 points, stop and report.

## 6. Stage 1: is the price different per layer?

For each layer L in {5, 7, 9, 11, 13, 15, 17, 19, 21} (all 24 if cheap):

1. **Write direction `u_L`:** unit vector of
   `mean(MLP output on loop tokens) - mean(MLP output on healthy tokens)` at layer L, from TRAIN. The edit subtracts it. For L = 15 and 19 also run the published `u` as a reference.
2. **Read side `c'_L`:** the soft fix formula above, at layer L, from TRAIN.
3. **Edit:** `down_proj_L += -alpha * u_L c'_L^T`.
4. **Gain** (TEST, teacher-forced on loop tokens): mean drop in log-probability of the actual next token, compared with base.
5. **Calibrate `alpha`** by bisection so every layer reaches the same gain `G`. Set `G` to the gain of the published fix on the same tokens. Also run `0.5 G` and `2 G`.
6. **Harm** (TEST, teacher-forced on healthy tokens): mean KL(base || edited) of the next-token distribution. Report math-healthy and non-math-healthy separately. Also report top-1 agreement.
7. **Price_L** = harm at gain `G`.

**Downstream probe (the forward-only predictor).** Without building the edit: add `eps * u_L` to the MLP output at layer L at every position and run forward. Record, per token, the output change on healthy tokens (KL / eps^2) and on loop tokens (log-prob change / eps). Combine with the read-out statistics to predict gain and harm for the edit. Report the rank correlation between predicted and measured price across layers.

**Gate 1 (pass criteria, fixed in advance):**
- Price varies by at least 3x across layers, and
- layers 15 and 19 are not both among the two cheapest, and
- predicted vs measured price has Spearman correlation of at least 0.7.

If the price curve is flat (under 1.5x), stop: the cross-layer idea does not help here. Report that plainly.

## 7. Stage 2: does the cross-layer split win?

Build these, all calibrated to the same gain `G` on TRAIN:
- **A:** soft fix at layers 15 and 19 (the layers the published edit used).
- **B:** soft fix at the single cheapest layer.
- **C:** split over the 4 cheapest layers. Model harm as `sum k_L a_L^2` and gain as `sum g_L a_L`; then `a_L` is proportional to `g_L / k_L`. Rescale the whole set once so measured gain equals `G`.
- **C-w:** same as C, but each per-layer fit uses harm-weighted statistics: `S_w = mean of s_t h h^T`, where `s_t` is the per-token downstream sensitivity from the probe.
- **Published fix** and **base** as references.

Evaluate each on TEST:
1. **Harm:** KL on healthy tokens (math and non-math).
2. **Arithmetic, thinking off:** 1,000 generated questions (add, subtract, multiply, compare), greedy. McNemar test against base.
3. **Simple facts, thinking off:** at least 300 short factual questions with known answers.
4. **Loop test, thinking on:** start each model 400 characters before onset ("entry") and 800 characters after ("escape"), full context, 500 new tokens, published sampling settings, 3 seeds. Report share of new lines that copy an earlier line, and how many finish thinking.
5. **Full benchmark:** MATH-500 with thinking on, published settings, for base, published, A and C. Report accuracy, share cut off by the token limit, and finished-but-wrong separately.

**Additivity check:** compare predicted harm for C (`sum k_L a_L^2`) with measured harm. Report the ratio.

**Gate 2 (pass criteria):**
- C has lower harm than both A and B at equal gain, and
- C is within 2 points of the published fix on MATH-500, and
- C loses no more than 1 point against base on the thinking-off tests.

## 8. Baselines

- Published fix (given).
- Soft fix at 15 and 19 (variant A).
- AlphaEdit-style hard projection of the published read-out (see `nullspace.py`); the sandbox found it does not help.
- FWSP Protected FisherGate, only if official code is available. Do not reimplement it from the paper summary; if there is no code, say so and skip it.
- Optional: a bias-only gradient edit, labelled as a gradient baseline.

## 9. What to deliver

1. `REPORT.md` with: the price curve, the Stage 2 table, the additivity ratio, each gate's verdict, and a section titled "What did not work".
2. Plots: price vs layer; predicted vs measured price; harm vs gain for A, B, C.
3. All raw outputs and a script that regenerates every table from them.
4. A short list of anything in this brief that turned out to be wrong.

State sample sizes and confidence intervals with every number. If a gate fails, stop there and write the report; a clear negative at Gate 1 is a valid result.

---

# Appendix A: sandbox scripts

Run order in the sandbox: getdelta, plan, collect, analyze, extra, nullspace, mksoft, answers2/3/4, looptest.

## `common.py`

shared helpers: data loading, loop-onset rule, prompt format

```python
import json
D='/home/claude/gate/dl/'
def load():
    probs={json.loads(l)['unique_id']:json.loads(l)['problem'] for l in open(D+'math500.jsonl')}
    base=[json.loads(l) for l in open(D+'samples_base_math500.jsonl')]
    ed=[json.loads(l) for l in open(D+'samples_edited_math500.jsonl')]
    return probs, base, ed
def onset(t):
    """char offset where the text starts repeating lines (period 1-4), sustained for 5 lines"""
    lines=t.split('\n'); starts=[0]
    for l in lines[:-1]: starts.append(starts[-1]+len(l)+1)
    S=[l.strip() for l in lines]
    for i in range(4,len(lines)-5):
        if len(S[i])<=15: continue
        for p in (1,2,3,4):
            if all(S[i+j]==S[i+j-p] for j in range(5)): return starts[i]
    return None
SUFFIX="\nPlease reason step by step, and put your final answer within \\boxed{}."
def prompt(tok, problem):
    return tok.apply_chat_template([{"role":"user","content":problem+SUFFIX}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
```

## `getdelta.py`

downloads only the two edited tensors and saves the published change as delta.npz

```python
import json, struct, subprocess, sys, numpy as np, torch
from safetensors import safe_open
URL="https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming/resolve/main/model.safetensors-00001-of-00001.safetensors"
def rng(a,b,out):
    subprocess.run(["curl","-sS","-m","300","-L","-r",f"{a}-{b}","-o",out,URL],check=True)
rng(0,7,"/tmp/h8"); n=struct.unpack("<Q",open("/tmp/h8","rb").read())[0]
rng(8,8+n-1,"/tmp/hdr"); hdr=json.loads(open("/tmp/hdr","rb").read())
base=safe_open("/home/claude/gate/base/model.safetensors-00001-of-00001.safetensors","pt")
out={}
for L in (15,19):
    name=f"model.language_model.layers.{L}.mlp.down_proj.weight"; e=hdr[name]; a,b=e["data_offsets"]
    rng(8+n+a, 8+n+b-1, f"/tmp/t{L}")
    w=torch.frombuffer(bytearray(open(f"/tmp/t{L}","rb").read()),dtype=torch.bfloat16).reshape(e["shape"]).float()
    w0=base.get_tensor(name).float(); d=w-w0
    cols=(d.abs().sum(0)>0).nonzero().flatten()
    s=torch.linalg.svdvals(d[:,cols])
    print(L, e["dtype"], e["shape"], "changed cols", len(cols), "changed weights", int((d!=0).sum()), "rel fro", float(d.norm()/w0.norm()), "top sv", s[:4].tolist())
    print("   col norm ratio (delta/base) mean", float((d[:,cols].norm(dim=0)/w0[:,cols].norm(dim=0)).mean()), "cols", cols[:12].tolist())
    out[f"d{L}"]=d.numpy()
np.savez_compressed("delta.npz",**out)
```

## `probe.py`

loads the model, prints the MLP structure, times a forward pass

```python
import sys, time, torch, json
from transformers import AutoTokenizer, AutoModelForImageTextToText
p = sys.argv[1]
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(p)
t0=time.time()
m = AutoModelForImageTextToText.from_pretrained(p, dtype=torch.float32, low_cpu_mem_usage=True).eval()
print('load s', round(time.time()-t0,1), type(m).__name__)
lm = m.model.language_model
print('layers', len(lm.layers)); L = lm.layers[15]
print([n for n,_ in L.named_children()]); print(L.mlp)
print('down_proj bias', L.mlp.down_proj.bias is not None, 'gate bias', L.mlp.gate_proj.bias is not None)
msgs=[{"role":"user","content":"What is $2^{10} + 24$?\nPlease reason step by step, and put your final answer within \\boxed{}."}]
pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
print(repr(pr[-120:]))
ids = tok(pr + "Here's my thought process. " * 100, return_tensors='pt').input_ids[:, :512]
with torch.no_grad():
    t0=time.time(); out = m(input_ids=ids); dt=time.time()-t0
print('tokens', ids.shape[1], 'forward s', round(dt,2), 'tok/s', round(ids.shape[1]/dt,1))
import resource; print('peak RSS GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2))
```

## `plan.py`

finds loop onsets and lists sequences to run

```python
import sys; sys.path.insert(0,'/home/claude/gate')
from common import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base')
probs,base,ed=load()
plan=[]
for r in base:
    o=onset(r['text'])
    if o is None or r['id'] not in probs: print('skip base', r['id'], o); continue
    end=o+2500; n=len(tok(prompt(tok,probs[r['id']])+r['text'][:end]).input_ids)
    plan.append(dict(kind='loop',id=r['id'],onset=o,end=end,ntok=n))
for r in ed:
    t=r['text']
    if '</think>' in t and '\\boxed' in t and onset(t) is None and r['id'] in probs:
        end=min(len(t), 7000); n=len(tok(prompt(tok,probs[r['id']])+t[:end]).input_ids)
        plan.append(dict(kind='healthy_e',id=r['id'],onset=None,end=end,ntok=n))
plan.sort(key=lambda d:(d['kind'],d['ntok']))
for p in plan: print(p)
json.dump(plan,open('/home/claude/gate/plan.json','w'))
```

## `collect.py`

records MLP inputs and neuron statistics (args: time budget seconds, max tokens)

```python
import sys, time, json, numpy as np, torch, torch.nn.functional as F, os
sys.path.insert(0,'/home/claude/gate'); from common import *
from transformers import AutoTokenizer, AutoModelForImageTextToText
torch.set_num_threads(2); torch.manual_seed(0); rs=np.random.RandomState(0)
budget=float(sys.argv[1]); maxtok=int(sys.argv[2])
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base')
probs,base,ed=load(); B={r['id']:r['text'] for r in base}; E={r['id']:r['text'] for r in ed}
plan=json.load(open('plan.json'))
jobs=[]
for p in plan:
    if p['kind']=='healthy_e': jobs.append(dict(p,start=0,tag='healthy_e'))
    else:
        end=p['onset']+1500
        if p['ntok']-450<=maxtok: jobs.append(dict(p,start=0,end=end,tag='loop_full'))
        else: jobs.append(dict(p,start=max(0,p['onset']-9000),end=end,tag='loop_trunc'))
jobs=[j for j in jobs if j['tag']!='loop_trunc']+[j for j in jobs if j['tag']=='loop_trunc'][:5]
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval()
lm=m.model.language_model; NL=len(lm.layers)
state={}
def mk(i):
    def hook(mod, args):
        x=args[0][0]                                   # [T,1024]
        state['x'][i]=x[state['pos']].to(torch.float16).numpy()
        h=F.silu(mod.gate_proj(x[state['hpos']]))*mod.up_proj(x[state['hpos']])
        state['hsq'][i]=(h*h).sum(0).numpy(); state['hmax'][i]=h.abs().max(0).values.numpy()
        if len(state['lpos']):
            hl=F.silu(mod.gate_proj(x[state['lpos']]))*mod.up_proj(x[state['lpos']]); state['lsq'][i]=(hl*hl).sum(0).numpy()
    return hook
for i,L in enumerate(lm.layers): L.mlp.register_forward_pre_hook(mk(i))
t_start=time.time()
for j in jobs:
    fn=f"acts/{j['tag']}__{j['id'].replace('/','_')}.npz"
    if os.path.exists(fn): continue
    if time.time()-t_start>budget: print('budget reached'); break
    text=(E if j['tag']=='healthy_e' else B)[j['id']]; seg=text[j['start']:j['end']]
    pr=prompt(tok,probs[j['id']]); enc=tok(pr+seg,return_offsets_mapping=True,return_tensors='pt')
    ids=enc.input_ids; off=enc.offset_mapping[0].numpy()[:,0]-len(pr)+j['start']   # char offset in original text
    T=ids.shape[1]; lab=np.full(T,-1)
    gen=off>=j['start']+0; gen&=(np.arange(T)>=len(tok(pr).input_ids))
    if j['tag']=='healthy_e': lab[gen]=0
    else:
        o=j['onset']; lab[gen&(off<o-3000)]=0; lab[gen&(off>=o-3000)&(off<o)]=1; lab[gen&(off>=o+300)]=2
        if j['tag']=='loop_trunc': lab[gen&(off<j['start']+2500)]=-1      # drop tokens with too little context
    def pick(c,n):
        idx=np.where(lab==c)[0]; return np.sort(rs.choice(idx,min(n,len(idx)),replace=False))
    pos=np.concatenate([pick(0,400),pick(1,200),pick(2,400)])
    state.update(pos=torch.tensor(pos),hpos=torch.tensor(np.where(lab==0)[0]),lpos=torch.tensor(np.where(lab==2)[0]),x={},hsq={},hmax={},lsq={})
    t0=time.time()
    with torch.no_grad(): m.model(input_ids=ids)
    np.savez(fn,x=np.stack([state['x'][i] for i in range(NL)]),lab=lab[pos],pos=pos,ids=ids[0].numpy(),
             hsq=np.stack([state['hsq'][i] for i in range(NL)]),hmax=np.stack([state['hmax'][i] for i in range(NL)]),nh=int((lab==0).sum()),
             lsq=np.stack([state['lsq'].get(i,np.zeros(3584)) for i in range(NL)]),nl=int((lab==2).sum()))
    import resource
    print(j['tag'],j['id'],'T',T,'labels',[(int(c),int((lab==c).sum())) for c in (0,1,2)],'s',round(time.time()-t0,1),'rssGB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2),flush=True)
print('done files',len(os.listdir('acts')))
```

## `analyze.py`

silent neurons, separability, leak bound, exposure of the published edit

```python
import numpy as np, glob, json, torch, torch.nn.functional as F
from safetensors import safe_open
from sklearn.metrics import roc_auc_score
np.set_printoptions(precision=3, suppress=True, linewidth=160)
files=sorted(f for f in glob.glob('acts/*.npz') if 'loop_trunc' not in f)
S=[]
for f in files:
    z=np.load(f); tag,pid=f.split('/')[-1][:-4].split('__')
    S.append(dict(tag=tag,pid=pid,x=z['x'].astype(np.float32),lab=z['lab'],pos=z['pos'],hsq=z['hsq'],hmax=z['hmax'],nh=int(z['nh']),lsq=z['lsq'],nl=int(z['nl'])))
loops=[s for s in S if s['tag']=='loop_full']; he=[s for s in S if s['tag']=='healthy_e']
print('sequences: loop',len(loops),'healthy_e',len(he),'| sampled tokens healthy',sum((s['lab']==0).sum() for s in S),'approach',sum((s['lab']==1).sum() for s in S),'loop',sum((s['lab']==2).sum() for s in S))
st=safe_open('base/model.safetensors-00001-of-00001.safetensors','pt'); W=lambda L,n: st.get_tensor(f'model.language_model.layers.{L}.mlp.{n}_proj.weight').float()
NL=24
# ---------- A. silent slots ----------
print('\n== A. silent neurons (RMS of hidden activation on healthy tokens, all ~%d tokens) =='%sum(s['nh'] for s in S))
nh=sum(s['nh'] for s in S); rows=[]
for L in range(NL):
    rms=np.sqrt(sum(s['hsq'][L] for s in S)/nh); mx=np.max([s['hmax'][L] for s in S],0); dn=W(L,'down').norm(dim=0).numpy()
    contrib=rms*dn; med=np.median(contrib); o=np.sort(contrib); e=contrib**2
    rows.append((L,(contrib<0.01*med).sum(),(contrib<0.05*med).sum(),(contrib<0.1*med).sum(), np.sort(e)[:64].sum()/e.sum(), (mx*dn<0.1*med).sum()))
print('layer  n<1%med  n<5%med  n<10%med  energy_share_bottom64  n(max<10%med)')
for r in rows: print('%5d %8d %8d %9d %14.2e %12d'%r)
print('totals over 24 layers (of %d neurons): <1%%: %d, <5%%: %d, <10%%: %d, max<10%%: %d'%(NL*3584,sum(r[1] for r in rows),sum(r[2] for r in rows),sum(r[3] for r in rows),sum(r[5] for r in rows)))
# ---------- B/C. separability + bound, leave-one-problem-out ----------
def fisher(Xh,Xl,lam=0.1,whiten=True):
    mu_h,mu_l=Xh.mean(0),Xl.mean(0); d=mu_l-mu_h
    if not whiten: return d
    C=np.cov(Xh.T); C+=lam*np.trace(C)/len(C)*np.eye(len(C)); return np.linalg.solve(C,d)
def lopo(L,whiten=True):
    out=[]
    for t in loops:
        tr=[s for s in S if s['pid']!=t['pid']]
        Xh=np.concatenate([s['x'][L][s['lab']==0] for s in tr]); Xl=np.concatenate([s['x'][L][s['lab']==2] for s in tr])
        k=fisher(Xh,Xl,whiten=whiten); zh=Xh@k; mu,sd=zh.mean(),zh.std(); M=((Xl@k).mean()-mu)/sd
        te=[s for s in S if s['pid']==t['pid']]
        f=lambda c: np.concatenate([(s['x'][L][s['lab']==c]@k-mu)/sd for s in te])
        ap=np.concatenate([(s['x'][L][s['lab']==1]@k-mu)/sd for s in te if s['tag']=='loop_full']); app=np.concatenate([s['pos'][s['lab']==1] for s in te if s['tag']=='loop_full'])
        out.append(dict(M=M,h=f(0),l=f(2),a=ap,apos=app,trh=(zh-mu)/sd))
    return out
print('\n== B. can a linear key separate loop tokens from healthy tokens? (leave-one-problem-out, 9 folds) ==')
print('layer  AUROC_fisher(mean, min fold)  AUROC_meandiff  M(sep in healthy-sigma)')
res={}
for L in range(NL):
    r=lopo(L); res[L]=r; au=[roc_auc_score(np.r_[np.zeros(len(o['h'])),np.ones(len(o['l']))],np.r_[o['h'],o['l']]) for o in r]
    r2=lopo(L,whiten=False); au2=[roc_auc_score(np.r_[np.zeros(len(o['h'])),np.ones(len(o['l']))],np.r_[o['h'],o['l']]) for o in r2]
    res[L+100]=(np.mean(au),np.min(au))
    print('%5d   %.4f  %.4f          %.4f        %.2f'%(L,np.mean(au),np.min(au),np.mean(au2),np.mean([o['M'] for o in r])))
print('\n== C. gate threshold, bound vs measured (held-out problems), standardized units ==')
print('layer thr   m   Cantelli_bound  healthy_fire(test)  loop_fire(test)  approach_fire  approach_early/late  Scarf_bound  E[relu] healthy(test)')
for L in (7,11,15,19,22):
    r=res[L]; rows=[]
    for o in r:
        t=o['M']/2; m=t; early=o['a'][o['apos']<np.median(o['apos'])]; late=o['a'][o['apos']>=np.median(o['apos'])]
        rows.append((t,m,1/(1+m*m),(o['h']>t).mean(),(o['l']>t).mean(),(o['a']>t).mean(),(early>t).mean(),(late>t).mean(),(np.sqrt(1+m*m)-m)/2,np.maximum(o['h']-t,0).mean()))
    a=np.mean(rows,0); print('%5d %.2f %.2f %10.4f %16.4f %16.4f %14.4f %10.3f/%.3f %12.4f %14.5f'%(L,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]))
print('strict threshold = 99.9th percentile of TRAIN healthy scores:')
for L in (7,11,15,19,22):
    rows=[]
    for o in res[L]:
        t=np.quantile(o['trh'],0.999); rows.append((t,(o['h']>t).mean(),(o['l']>t).mean(),(o['a']>t).mean()))
    a=np.mean(rows,0); mn=np.min(rows,0); print('  layer %2d thr %.2f sigma: healthy_fire(test) %.4f  loop_fire(test) mean %.3f (worst fold %.3f)  approach_fire %.3f'%(L,a[0],a[1],a[2],mn[2],a[3]))
# ---------- D. exposure of the published always-on edit ----------
print('\n== D. published edit (rank-1, 64 columns) : how hard does it act on healthy vs loop tokens? ==')
dz=np.load('delta.npz')
for L in (15,19):
    D=torch.tensor(dz[f'd{L}']); G,U,Wd=W(L,'gate'),W(L,'up'),W(L,'down')
    u,s,vt=torch.linalg.svd(D,full_matrices=False); c=vt[0]*s[0]; uu=u[:,0]
    grp={'healthy (pre-loop text)':[],'healthy (edited-model solutions)':[],'approach':[],'loop':[]}
    for sq in S:
        x=torch.tensor(sq['x'][L]); h=F.silu(x@G.T)*(x@U.T); rel=((h@D.T).norm(dim=1)/(h@Wd.T).norm(dim=1)).numpy(); a=(h@c).numpy()
        for c_,name in ((0,'healthy (pre-loop text)' if sq['tag']=='loop_full' else 'healthy (edited-model solutions)'),(1,'approach'),(2,'loop')):
            mk=sq['lab']==c_
            if mk.any(): grp[name].append(np.c_[rel[mk],a[mk]])
    print(' layer',L)
    al={k:np.concatenate(v) for k,v in grp.items()}
    for k,v in al.items(): print('   %-34s n=%5d  |delta out|/|mlp out| median %.3f  mean %.3f   signed read-out c.h mean %+.3f sd %.3f'%(k,len(v),np.median(v[:,0]),v[:,0].mean(),v[:,1].mean(),v[:,1].std()))
    hh=np.concatenate([al['healthy (pre-loop text)'],al['healthy (edited-model solutions)']]); ll=al['loop']
    y=np.r_[np.zeros(len(hh)),np.ones(len(ll))]
    print('   AUROC of edit strength |delta| as a loop detector: %.3f ; of signed read-out: %.3f'%(roc_auc_score(y,np.r_[hh[:,0],ll[:,0]]),roc_auc_score(y,np.r_[hh[:,1],ll[:,1]])))
    print('   exposure ratio  mean|delta| healthy / mean|delta| loop = %.2f'%(hh[:,0].mean()/ll[:,0].mean()))
```

## `extra.py`

slot cost and bias-free threshold

```python
import numpy as np, glob, torch, torch.nn.functional as F
from safetensors import safe_open
files=sorted(f for f in glob.glob('acts/*.npz') if 'loop_trunc' not in f)
S=[]
for f in files:
    z=np.load(f); tag,pid=f.split('/')[-1][:-4].split('__'); S.append(dict(tag=tag,pid=pid,x=z['x'].astype(np.float32),lab=z['lab'],hsq=z['hsq'],nh=int(z['nh'])))
st=safe_open('base/model.safetensors-00001-of-00001.safetensors','pt')
nh=sum(s['nh'] for s in S)
for L in (15,19):
    dn=st.get_tensor(f'model.language_model.layers.{L}.mlp.down_proj.weight').float().norm(dim=0).numpy()
    c=np.sqrt(sum(s['hsq'][L] for s in S)/nh)*dn; e=c**2
    print(f'layer {L}: quietest neuron = {c.min()/np.median(c):.2f} of median contribution; energy share of quietest 1 / 8 / 64 neurons: {np.sort(e)[:1].sum()/e.sum():.1e} / {np.sort(e)[:8].sum()/e.sum():.1e} / {np.sort(e)[:64].sum()/e.sum():.1e}')
    X=np.concatenate([s['x'][L] for s in S]); nrm=np.linalg.norm(X,axis=1); mu=X.mean(0); p=X@mu/(mu@mu)
    print(f'   input norm mean {nrm.mean():.2f} cv {nrm.std()/nrm.mean():.3f} | projection on mean direction: mean {p.mean():.3f} cv {p.std()/p.mean():.3f}  (|mean|/|x| = {np.linalg.norm(mu)/nrm.mean():.3f})')
    # bias-free SwiGLU detector, leave-one-problem-out
    loops=[s for s in S if s['tag']=='loop_full']; rows=[]
    for t in loops:
        tr=[s for s in S if s['pid']!=t['pid']]; te=[s for s in S if s['pid']==t['pid']]
        Xh=np.concatenate([s['x'][L][s['lab']==0] for s in tr]); Xl=np.concatenate([s['x'][L][s['lab']==2] for s in tr])
        C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0))
        zh=Xh@k; m0,sd=zh.mean(),zh.std(); k=k/sd; thr=np.quantile(Xh@k,0.999)
        mu_tr=np.concatenate([s['x'][L] for s in tr]).mean(0); bdir=mu_tr/(mu_tr@mu_tr)        # pseudo-bias: b.x ~ 1
        kb=k-thr*bdir                                                                          # kb.x ~ k.x - thr, no bias term used
        f=lambda c,key: np.concatenate([s['x'][L][s['lab']==c]@key for s in te])
        for name,g in (('ideal bias',lambda c: f(c,k)-thr),('pseudo-bias',lambda c: f(c,kb))):
            beta=2.0; act=lambda z: (z*beta)/(1+np.exp(-z*beta))/beta*np.maximum(np.sign(z),0)+0   # relu-like reference
            sw=lambda z: (1/(1+np.exp(-beta*z)))*beta*z * (bdir@mu_tr)                               # silu(beta z) * (b.x~1)
            zh_,zl_,za_=g(0),g(2),g(1) if any((s['lab']==1).any() for s in te) else np.zeros(1)
            rows.append((name,(zh_>0).mean(),(zl_>0).mean(),np.abs(sw(zh_)).mean(),np.abs(sw(zl_)).mean()))
    for name in ('ideal bias','pseudo-bias'):
        a=np.mean([r[1:] for r in rows if r[0]==name],0)
        print(f'   detector with {name:11s}: fires on healthy {a[0]:.4f}, on loop {a[1]:.3f} | mean |SwiGLU activation| healthy {a[2]:.4f} vs loop {a[3]:.2f}  -> leak ratio {a[2]/a[3]:.4f}')
```

## `nullspace.py`

AlphaEdit-style hard projection vs the soft optimum, leave-one-problem-out

```python
import numpy as np, glob, torch, torch.nn.functional as F
from safetensors import safe_open
files=sorted(f for f in glob.glob('acts/*.npz') if 'loop_trunc' not in f)
st=safe_open('base/model.safetensors-00001-of-00001.safetensors','pt'); W=lambda L,n: st.get_tensor(f'model.language_model.layers.{L}.mlp.{n}_proj.weight').float()
dz=np.load('delta.npz')
for L in (15,19):
    G,U=W(L,'gate'),W(L,'up'); S=[]
    for f in files:
        z=np.load(f); tag,pid=f.split('/')[-1][:-4].split('__'); x=torch.tensor(z['x'][L].astype(np.float32))
        S.append(dict(tag=tag,pid=pid,h=(F.silu(x@G.T)*(x@U.T)).numpy().astype(np.float64),lab=z['lab']))
    D=torch.tensor(dz[f'd{L}']); u,s,vt=torch.linalg.svd(D,full_matrices=False); c=(vt[0]*s[0]).numpy().astype(np.float64)
    loops=[q for q in S if q['tag']=='loop_full']; R={}
    def add(name,v,te):
        hh=np.concatenate([q['h'][q['lab']==0] for q in te])@v; ll=np.concatenate([q['h'][q['lab']==2] for q in te])@v
        R.setdefault(name,[]).append((np.abs(hh).mean()/np.abs(ll).mean(), ll.mean(), hh.mean(), hh.std()))
    for t in loops:
        tr=[q for q in S if q['pid']!=t['pid']]; te=[q for q in S if q['pid']==t['pid']]
        Hh=np.concatenate([q['h'][q['lab']==0] for q in tr]); Hl=np.concatenate([q['h'][q['lab']==2] for q in tr]); mul=Hl.mean(0)
        sc=lambda v: v/((Hl@v).mean())                       # normalise: mean loop read-out = 1 on train
        add('published edit read-out',sc(c),te)
        M2=Hh.T@Hh/len(Hh); ev,V=np.linalg.eigh(M2); V=V[:,::-1]; ev=ev[::-1]
        for r in (1,16,64,256,1024):
            cp=c-V[:,:r]@(V[:,:r].T@c); add(f'published, top-{r} healthy dirs projected out',sc(cp),te)
        thr=(ev>1e-2*ev[0]).sum(); R.setdefault('_n',[]).append(thr)
        lam=0.05*np.trace(M2)/len(M2); add('soft optimum: min healthy energy, fixed loop response',sc(np.linalg.solve(M2+lam*np.eye(len(M2)),mul)),te)
    print(f'layer {L}  (healthy second-moment matrix: {int(np.mean(R.pop("_n")))} of 3584 eigen-directions above 1% of the top one)')
    print('   read-out vector                                         leak = mean|healthy| / mean|loop|   loop mean (test)   healthy mean  sd')
    for k,v in R.items():
        a=np.mean(v,0); print('   %-56s %8.4f %22.2f %14.3f %6.3f'%(k,a[0],a[1],a[2],a[3]))
```

## `mksoft.py`

builds the soft fix and saves delta_soft.npz

```python
import numpy as np, glob, torch, torch.nn.functional as F
from safetensors import safe_open
files=sorted(f for f in glob.glob('acts/*.npz') if 'loop_trunc' not in f)
st=safe_open('base/model.safetensors-00001-of-00001.safetensors','pt'); W=lambda L,n: st.get_tensor(f'model.language_model.layers.{L}.mlp.{n}_proj.weight').float()
dz=np.load('delta.npz'); out={}
for L in (15,19):
    G,U=W(L,'gate'),W(L,'up'); Hh=[];Hl=[]
    for f in files:
        z=np.load(f); x=torch.tensor(z['x'][L].astype(np.float32)); h=(F.silu(x@G.T)*(x@U.T)).numpy().astype(np.float64)
        Hh.append(h[z['lab']==0]); Hl.append(h[z['lab']==2])
    Hh=np.concatenate(Hh); Hl=np.concatenate(Hl)
    D=torch.tensor(dz[f'd{L}']); u,s,vt=torch.linalg.svd(D,full_matrices=False); uu=u[:,0].numpy().astype(np.float64); c=(vt[0]*s[0]).numpy().astype(np.float64)
    M2=Hh.T@Hh/len(Hh); cs=np.linalg.solve(M2+0.05*np.trace(M2)/len(M2)*np.eye(len(M2)),Hl.mean(0))
    cs*= (Hl@c).mean()/(Hl@cs).mean()                     # same average strength on loop tokens as the published edit
    Ds=np.outer(uu,cs).astype(np.float32); out[f'd{L}']=Ds
    lk=lambda v: np.abs(Hh@v).mean()/np.abs(Hl@v).mean()
    print(f'layer {L}: loop read-out mean published {(Hl@c).mean():.3f} soft {(Hl@cs).mean():.3f} | leak published {lk(c):.3f} soft {lk(cs):.3f} (in-sample) | weights changed published {int((D!=0).sum())} soft {int((Ds!=0).sum())} | rel fro published {float(D.norm()/W(L,"down").norm()):.3f} soft {float(np.linalg.norm(Ds)/W(L,"down").norm()):.3f}')
np.savez_compressed('delta_soft.npz',**out)
```

## `answers.py`

first 100-question answer test

```python
import sys, time, json, re, glob, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/home/claude/gate'); from common import *
from transformers import AutoTokenizer, AutoModelForImageTextToText
torch.set_num_threads(2); rs=np.random.RandomState(1)
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base'); tok.padding_side='left'
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval()
lm=m.model.language_model; dz=np.load('delta.npz'); D={L:torch.tensor(dz[f'd{L}']) for L in (15,19)}
def variant(v, cur=[None]):
    if cur[0]=='edit': 
        for L in D: lm.layers[L].mlp.down_proj.weight.data-=D[L]
    if v=='edit':
        for L in D: lm.layers[L].mlp.down_proj.weight.data+=D[L]
    cur[0]=v
# ---- detector (Fisher key at layer 15 from stored activations), counts firing on any input ----
S=[np.load(f) for f in sorted(glob.glob('acts/*.npz')) if 'loop_trunc' not in f]
Xh=np.concatenate([z['x'][15][z['lab']==0] for z in S]).astype(np.float64); Xl=np.concatenate([z['x'][15][z['lab']==2] for z in S]).astype(np.float64)
C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0)); thr=np.quantile(Xh@k,0.999)
kt=torch.tensor(k,dtype=torch.float32); fire={'n':0,'tot':0,'on':False}
def det(mod,args):
    if fire['on']: z=args[0]@kt; fire['n']+=int((z>thr).sum()); fire['tot']+=z.numel()
lm.layers[15].mlp.register_forward_pre_hook(det)
# ---- questions with known answers, thinking OFF ----
Q=[]
for _ in range(30):
    a,b=rs.randint(10,500,2); Q.append((f"What is {a} + {b}? Answer with just the number.",str(a+b)))
for _ in range(15):
    a,b=sorted(rs.randint(10,500,2))[::-1]; Q.append((f"What is {a} - {b}? Answer with just the number.",str(a-b)))
for _ in range(15):
    a,b=rs.randint(2,10),rs.randint(11,60); Q.append((f"What is {a} times {b}? Answer with just the number.",str(a*b)))
facts=[("What is the capital of France?","paris"),("What is the capital of Japan?","tokyo"),("What is the capital of Italy?","rome"),("What is the capital of Germany?","berlin"),("What is the capital of Spain?","madrid"),("What is the capital of Russia?","moscow"),("What is the capital of Egypt?","cairo"),("What is the capital of Canada?","ottawa"),("What is the capital of Australia?","canberra"),("What is the capital of India?","delhi"),
("What is the chemical symbol for gold?","au"),("What is the chemical formula of water?","h2o"),("How many days are in a week?","7|seven"),("How many months are in a year?","12|twelve"),("What planet is known as the Red Planet?","mars"),("What is the largest planet in our solar system?","jupiter"),("What gas do plants absorb from the air?","carbon dioxide|co2"),("What is the freezing point of water in Celsius?","0|zero"),("How many legs does a spider have?","8|eight"),("What is the opposite of hot?","cold"),
("What color do you get by mixing blue and yellow?","green"),("Who wrote Romeo and Juliet?","shakespeare"),("What is the square root of 81?","9|nine"),("How many sides does a triangle have?","3|three"),("How many minutes are in an hour?","60|sixty"),("What is the largest ocean on Earth?","pacific"),("What is the tallest mountain on Earth?","everest"),("Which animal is known as the king of the jungle?","lion"),("What is the first letter of the English alphabet?","a"),("What is the boiling point of water in Celsius?","100"),
("How many continents are there?","7|seven"),("What is the past tense of 'go'?","went"),("What is the plural of 'mouse'?","mice"),("Which is bigger, 17 or 71?","71"),("What comes after Tuesday?","wednesday"),("What is half of 50?","25"),("How many hours are in a day?","24"),("What is 10 squared?","100"),("What language is spoken in Brazil?","portuguese"),("What is the currency of Japan?","yen")]
Q+= [(q+" Answer in a few words.",a) for q,a in facts]
def ok(out,ans):
    o=out.lower()
    if ans.isdigit() and len(ans)>1 or re.fullmatch(r'\d+',ans): return re.search(r'(?<!\d)'+ans+r'(?!\d)',o.replace(',','')) is not None
    return any((re.search(r'(?<![a-z0-9])'+re.escape(a)+r'(?![a-z0-9])',o) is not None) for a in ans.split('|'))
def run(v):
    variant(v); outs=[]; t0=time.time(); fire.update(n=0,tot=0,on=(v=='base'))
    for i in range(0,len(Q),10):
        ps=[tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q,_ in Q[i:i+10]]
        enc=tok(ps,return_tensors='pt',padding=True)
        with torch.no_grad(): g=m.generate(**enc,max_new_tokens=16,do_sample=False)
        outs+=tok.batch_decode(g[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
        if i==0: print(v,'first batch s',round(time.time()-t0,1),repr(outs[0][:60]),flush=True)
    fire['on']=False; return outs
ob=run('base'); print('detector fired on',fire['n'],'of',fire['tot'],'token positions during base runs')
oe=run('edit')
cb=np.array([ok(o,a) for o,(q,a) in zip(ob,Q)]); ce=np.array([ok(o,a) for o,(q,a) in zip(oe,Q)])
def rep(name,sl):
    print(f'{name:22s} n={sl.stop-sl.start:3d}  base acc {cb[sl].mean():.3f}  edited acc {ce[sl].mean():.3f}  same text {np.mean([a.strip()==b.strip() for a,b in zip(ob[sl],oe[sl])]):.3f}  both-right {(cb[sl]&ce[sl]).sum()} base-only {(cb[sl]&~ce[sl]).sum()} edit-only {(~cb[sl]&ce[sl]).sum()} both-wrong {(~cb[sl]&~ce[sl]).sum()}')
rep('arithmetic',slice(0,60)); rep('simple facts',slice(60,100)); rep('all',slice(0,100))
json.dump(dict(Q=Q,base=ob,edit=oe),open('answers_out.json','w'),indent=1)
dif=[(Q[i][0],ob[i].strip(),oe[i].strip()) for i in range(len(Q)) if cb[i]!=ce[i]]
print('answers whose correctness changed:'); [print('  ',d) for d in dif[:12]]
```

## `answers2.py`

300 arithmetic questions (arg: base or edit)

```python
import sys, time, json, re, glob, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
v=sys.argv[1]; torch.set_num_threads(2); rs=np.random.RandomState(7)
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base'); tok.padding_side='left'
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval()
lm=m.model.language_model
if v=='edit':
    dz=np.load('delta.npz')
    for L in (15,19): lm.layers[L].mlp.down_proj.weight.data+=torch.tensor(dz[f'd{L}'])
S=[np.load(f) for f in sorted(glob.glob('acts/*.npz')) if 'loop_trunc' not in f]
Xh=np.concatenate([z['x'][15][z['lab']==0] for z in S]).astype(np.float64); Xl=np.concatenate([z['x'][15][z['lab']==2] for z in S]).astype(np.float64)
C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0)); thr=np.quantile(Xh@k,0.999); kt=torch.tensor(k,dtype=torch.float32)
fire={'n':0,'tot':0,'mask':None}
def det(mod,args):
    z=args[0]@kt; mk=fire['mask']
    if mk is not None and mk.shape==z.shape: fire['n']+=int(((z>thr)&mk).sum()); fire['tot']+=int(mk.sum())
lm.layers[15].mlp.register_forward_pre_hook(det)
Q=[]
for _ in range(110): a,b=rs.randint(10,500,2); Q.append((f"What is {a} + {b}? Answer with just the number.",str(a+b)))
for _ in range(80):  a,b=sorted(rs.randint(10,500,2))[::-1]; Q.append((f"What is {a} - {b}? Answer with just the number.",str(a-b)))
for _ in range(80):  a,b=rs.randint(2,10),rs.randint(11,60); Q.append((f"What is {a} times {b}? Answer with just the number.",str(a*b)))
for _ in range(30):  a=rs.randint(100,1000); b=rs.randint(100,1000); Q.append((f"Which number is larger, {a} or {b}? Answer with just the number.",str(max(a,b))))
outs=[]; t0=time.time()
for i in range(0,len(Q),10):
    ps=[tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q,_ in Q[i:i+10]]
    enc=tok(ps,return_tensors='pt',padding=True); fire['mask']=enc.attention_mask.bool()      # count only the prompt pass, real tokens
    with torch.no_grad(): g=m.generate(**enc,max_new_tokens=12,do_sample=False)
    outs+=tok.batch_decode(g[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
ok=[re.search(r'(?<!\d)'+a+r'(?!\d)',o.replace(',','')) is not None for o,(q,a) in zip(outs,Q)]
json.dump(dict(Q=Q,out=outs,ok=ok),open(f'ans2_{v}.json','w'))
print(v,'n',len(Q),'acc',round(float(np.mean(ok)),4),'secs',round(time.time()-t0),'| detector fired on',fire['n'],'of',fire['tot'],'real prompt tokens')
```

## `answers3.py`

same, adds the switched (gated) variant

```python
import sys, time, json, re, glob, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
v=sys.argv[1]; torch.set_num_threads(2); rs=np.random.RandomState(7)
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base'); tok.padding_side='left'
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval()
lm=m.model.language_model
if v=='edit':
    dz=np.load('delta.npz')
    for L in (15,19): lm.layers[L].mlp.down_proj.weight.data+=torch.tensor(dz[f'd{L}'])
S=[np.load(f) for f in sorted(glob.glob('acts/*.npz')) if 'loop_trunc' not in f]
Xh=np.concatenate([z['x'][15][z['lab']==0] for z in S]).astype(np.float64); Xl=np.concatenate([z['x'][15][z['lab']==2] for z in S]).astype(np.float64)
C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0)); thr=np.quantile(Xh@k,0.999); kt=torch.tensor(k,dtype=torch.float32)
fire={'n':0,'tot':0,'mask':None}
import torch.nn.functional as F
DD={L:torch.tensor(np.load('delta.npz')[f'd{L}']) for L in (15,19)} if v=='gated' else {}
def det(mod,args):
    z=args[0]@kt; mk=fire['mask']; fire['cur']=(z>thr)
    fire['gen_n']=fire.get('gen_n',0)+int((z>thr).sum()); fire['gen_tot']=fire.get('gen_tot',0)+z.numel()
    if mk is not None and mk.shape==z.shape: fire['n']+=int(((z>thr)&mk).sum()); fire['tot']+=int(mk.sum())
lm.layers[15].mlp.register_forward_pre_hook(det)
def mkact(L):
    def act(mod,args,out):
        x=args[0]; h=F.silu(mod.gate_proj(x))*mod.up_proj(x); return out+(h@DD[L].T)*fire['cur'].unsqueeze(-1)
    return act
if v=='gated':
    for L in (15,19): lm.layers[L].mlp.register_forward_hook(mkact(L))
Q=[]
for _ in range(110): a,b=rs.randint(10,500,2); Q.append((f"What is {a} + {b}? Answer with just the number.",str(a+b)))
for _ in range(80):  a,b=sorted(rs.randint(10,500,2))[::-1]; Q.append((f"What is {a} - {b}? Answer with just the number.",str(a-b)))
for _ in range(80):  a,b=rs.randint(2,10),rs.randint(11,60); Q.append((f"What is {a} times {b}? Answer with just the number.",str(a*b)))
for _ in range(30):  a=rs.randint(100,1000); b=rs.randint(100,1000); Q.append((f"Which number is larger, {a} or {b}? Answer with just the number.",str(max(a,b))))
outs=[]; t0=time.time()
for i in range(0,len(Q),10):
    ps=[tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q,_ in Q[i:i+10]]
    enc=tok(ps,return_tensors='pt',padding=True); fire['mask']=enc.attention_mask.bool()      # count only the prompt pass, real tokens
    with torch.no_grad(): g=m.generate(**enc,max_new_tokens=12,do_sample=False)
    outs+=tok.batch_decode(g[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
ok=[re.search(r'(?<!\d)'+a+r'(?!\d)',o.replace(',','')) is not None for o,(q,a) in zip(outs,Q)]
json.dump(dict(Q=Q,out=outs,ok=ok),open(f'ans2_{v}.json','w'))
print(v,'n',len(Q),'acc',round(float(np.mean(ok)),4),'secs',round(time.time()-t0),'| detector fired on',fire['n'],'of',fire['tot'],'real prompt tokens | all positions incl. generated and padding:',fire.get('gen_n'),'of',fire.get('gen_tot'))
```

## `answers4.py`

same, adds soft and gatedsoft variants

```python
import sys, time, json, re, glob, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
v=sys.argv[1]; torch.set_num_threads(2); rs=np.random.RandomState(7)
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base'); tok.padding_side='left'
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval()
lm=m.model.language_model
if v in ('edit','soft'):
    dz=np.load('delta.npz' if v=='edit' else 'delta_soft.npz')
    for L in (15,19): lm.layers[L].mlp.down_proj.weight.data+=torch.tensor(dz[f'd{L}'])
S=[np.load(f) for f in sorted(glob.glob('acts/*.npz')) if 'loop_trunc' not in f]
Xh=np.concatenate([z['x'][15][z['lab']==0] for z in S]).astype(np.float64); Xl=np.concatenate([z['x'][15][z['lab']==2] for z in S]).astype(np.float64)
C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0)); thr=np.quantile(Xh@k,0.999); kt=torch.tensor(k,dtype=torch.float32)
fire={'n':0,'tot':0,'mask':None}
import torch.nn.functional as F
DD={L:torch.tensor(np.load('delta.npz' if v=='gated' else 'delta_soft.npz')[f'd{L}']) for L in (15,19)} if v in ('gated','gatedsoft') else {}
def det(mod,args):
    z=args[0]@kt; mk=fire['mask']; fire['cur']=(z>thr)
    fire['gen_n']=fire.get('gen_n',0)+int((z>thr).sum()); fire['gen_tot']=fire.get('gen_tot',0)+z.numel()
    if mk is not None and mk.shape==z.shape: fire['n']+=int(((z>thr)&mk).sum()); fire['tot']+=int(mk.sum())
lm.layers[15].mlp.register_forward_pre_hook(det)
def mkact(L):
    def act(mod,args,out):
        x=args[0]; h=F.silu(mod.gate_proj(x))*mod.up_proj(x); return out+(h@DD[L].T)*fire['cur'].unsqueeze(-1)
    return act
if v in ('gated','gatedsoft'):
    for L in (15,19): lm.layers[L].mlp.register_forward_hook(mkact(L))
Q=[]
for _ in range(110): a,b=rs.randint(10,500,2); Q.append((f"What is {a} + {b}? Answer with just the number.",str(a+b)))
for _ in range(80):  a,b=sorted(rs.randint(10,500,2))[::-1]; Q.append((f"What is {a} - {b}? Answer with just the number.",str(a-b)))
for _ in range(80):  a,b=rs.randint(2,10),rs.randint(11,60); Q.append((f"What is {a} times {b}? Answer with just the number.",str(a*b)))
for _ in range(30):  a=rs.randint(100,1000); b=rs.randint(100,1000); Q.append((f"Which number is larger, {a} or {b}? Answer with just the number.",str(max(a,b))))
outs=[]; t0=time.time()
for i in range(0,len(Q),10):
    ps=[tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q,_ in Q[i:i+10]]
    enc=tok(ps,return_tensors='pt',padding=True); fire['mask']=enc.attention_mask.bool()      # count only the prompt pass, real tokens
    with torch.no_grad(): g=m.generate(**enc,max_new_tokens=12,do_sample=False)
    outs+=tok.batch_decode(g[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
ok=[re.search(r'(?<!\d)'+a+r'(?!\d)',o.replace(',','')) is not None for o,(q,a) in zip(outs,Q)]
json.dump(dict(Q=Q,out=outs,ok=ok),open(f'ans2_{v}.json','w'))
print(v,'n',len(Q),'acc',round(float(np.mean(ok)),4),'secs',round(time.time()-t0),'| detector fired on',fire['n'],'of',fire['tot'],'real prompt tokens | all positions incl. generated and padding:',fire.get('gen_n'),'of',fire.get('gen_tot'))
```

## `looptest.py`

loop entry/escape test (args: variant test seed new_tokens context_chars time_budget batch_size)

```python
import sys, time, json, glob, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/home/claude/gate'); from common import *
from transformers import AutoTokenizer, AutoModelForImageTextToText, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
v,test,seed,NEW,CTX=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
torch.set_num_threads(2)
tok=AutoTokenizer.from_pretrained('/home/claude/gate/base'); tok.padding_side='left'
m=AutoModelForImageTextToText.from_pretrained('/home/claude/gate/base',dtype=torch.float32,low_cpu_mem_usage=True).eval(); lm=m.model.language_model
if v in ('edit','soft'):
    dz=np.load('delta.npz' if v=='edit' else 'delta_soft.npz')
    for L in (15,19): lm.layers[L].mlp.down_proj.weight.data+=torch.tensor(dz[f'd{L}'])
fire={'n':0,'tot':0}
if v=='gated':
    S=[np.load(f) for f in sorted(glob.glob('acts/*.npz')) if 'loop_trunc' not in f]
    Xh=np.concatenate([z['x'][15][z['lab']==0] for z in S]).astype(np.float64); Xl=np.concatenate([z['x'][15][z['lab']==2] for z in S]).astype(np.float64)
    C=np.cov(Xh.T); C+=0.1*np.trace(C)/len(C)*np.eye(len(C)); k=np.linalg.solve(C,Xl.mean(0)-Xh.mean(0)); thr=float(np.quantile(Xh@k,0.999)); kt=torch.tensor(k,dtype=torch.float32)
    DD={L:torch.tensor(np.load('delta.npz')[f'd{L}']) for L in (15,19)}
    def det(mod,args):
        z=args[0]@kt; fire['cur']=(z>thr)
        if args[0].shape[1]==1: fire['n']+=int((z>thr).sum()); fire['tot']+=z.numel()     # count generated steps only
    lm.layers[15].mlp.register_forward_pre_hook(det)
    def mk(L):
        def act(mod,args,out):
            x=args[0]; h=F.silu(mod.gate_proj(x))*mod.up_proj(x); return out+(h@DD[L].T)*fire['cur'].unsqueeze(-1)
        return act
    for L in (15,19): lm.layers[L].mlp.register_forward_hook(mk(L))
probs,base,ed=load(); B={r['id']:r['text'] for r in base}
plan=[p for p in json.load(open('plan.json')) if p['kind']=='loop'][:9]
ps=[];meta=[]
for p in plan:
    t=B[p['id']]; end=p['onset']+(-400 if test=='entry' else 800); start=max(0,end-CTX)
    pre=t[start:end]; pr=prompt(tok,probs[p['id']]); ps.append(pr+pre); meta.append(dict(id=p['id'],prefix=pre,full_prefix=t[:end],plen=len(tok(pr).input_ids)))
V=m.config.text_config.vocab_size; import gc, ctypes; gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)
t0=time.time(); outs=[]; ntok=[]; BS=int(sys.argv[7])
class Clock(StoppingCriteria):
    def __call__(s,input_ids,scores,**k): return time.time()-t0>float(sys.argv[6])
torch.manual_seed(seed)
for c in range(0,len(ps),BS):
    P=ps[c:c+BS]; M=meta[c:c+BS]; enc=tok(P,return_tensors='pt',padding=True); T=enc.input_ids.shape[1]
    class Presence(LogitsProcessor):                  # vLLM-style presence penalty 1.5 over the assistant text so far
        def __init__(s):
            s.seen=torch.zeros(len(P),V,dtype=torch.bool); s.last=T
            for i,mt in enumerate(M):
                n=int(enc.attention_mask[i].sum()); ids=enc.input_ids[i,T-n+mt['plen']:]; s.seen[i,ids]=True
        def __call__(s,input_ids,scores):
            if input_ids.shape[1]>s.last: s.seen[torch.arange(len(P)),input_ids[:,-1]]=True; s.last=input_ids.shape[1]
            return scores-1.5*s.seen[:, :scores.shape[1]].float()
    with torch.no_grad():
        g=m.generate(**enc,max_new_tokens=NEW,do_sample=True,temperature=0.6,top_p=0.95,top_k=20,logits_processor=LogitsProcessorList([Presence()]),stopping_criteria=StoppingCriteriaList([Clock()]))
    outs+=tok.batch_decode(g[:,T:],skip_special_tokens=False); ntok.append(g.shape[1]-T); del g; gc.collect()
    print('chunk',c,'ctx',T,'new',ntok[-1],'elapsed',round(time.time()-t0),flush=True)
def stats(mt,o):
    o=o.split('<|im_end|>')[0].replace('<|endoftext|>','')
    prev=set(l.strip() for l in mt['full_prefix'].split('\n') if len(l.strip())>15); rep=n=0
    for l in o.split('\n')[1:-1] if o.count('\n')>1 else []:
        l=l.strip()
        if len(l)<=15: continue
        n+=1; rep+=(l in prev); prev.add(l)
    return dict(rep_frac=(rep/n if n else 0.0),lines=n,closed=('</think>' in o),chars=len(o))
res=[dict(id=mt['id'],out=o,**stats(mt,o)) for mt,o in zip(meta,outs)]
json.dump(res,open(f'loop_{test}_{v}_s{seed}.json','w'))
print(v,test,'seed',seed,'new tokens',ntok,'secs',round(time.time()-t0),'| mean repeat frac %.3f'%np.mean([r['rep_frac'] for r in res]),'| looping (>0.5):',sum(r['rep_frac']>0.5 for r in res),'of',len(res),'| closed think:',sum(r['closed'] for r in res),'| gate fired' ,fire['n'],'of',fire['tot'])
print('   per problem repeat frac:',[round(r['rep_frac'],2) for r in res])
```

# Appendix B: sandbox results (`results.txt`)

```text
Gated-edit kill tests on Qwen/Qwen3.5-0.8B (CPU sandbox, 2 Dec 2026)
Data: published base/edited MATH-500 sample generations from RikiyaT/Qwen3.5-0.8B-weight-space-programming, teacher-forced through the base model.

sequences: loop 9 healthy_e 7 | sampled tokens healthy 6400 approach 1800 loop 3391

== A. silent neurons (RMS of hidden activation on healthy tokens, all ~63607 tokens) ==
layer  n<1%med  n<5%med  n<10%med  energy_share_bottom64  n(max<10%med)
    0        0        0         0       4.30e-03            0
    1        0        0         0       5.59e-03            0
    2        0        0         0       5.27e-03            0
    3        0        0         0       6.36e-03            0
    4        0        0         0       5.48e-03            0
    5        0        0         0       5.05e-03            0
    6        0        0         0       4.24e-03            0
    7        0        0         0       4.14e-03            0
    8        0        0         0       4.50e-03            0
    9        0        0         0       4.97e-03            0
   10        0        0         0       3.72e-03            0
   11        0        0         0       3.66e-03            0
   12        0        0         0       3.56e-03            0
   13        0        0         0       3.60e-03            0
   14        0        0         0       2.19e-03            0
   15        0        0         0       2.18e-03            0
   16        0        0         0       2.65e-03            0
   17        0        0         0       2.80e-03            0
   18        0        0         0       2.74e-03            0
   19        0        0         0       2.62e-03            0
   20        0        0         0       2.43e-03            0
   21        0        0         0       1.85e-03            0
   22        0        0         0       1.45e-03            0
   23        0        0         0       7.73e-04            0
totals over 24 layers (of 86016 neurons): <1%: 0, <5%: 0, <10%: 0, max<10%: 0

== B. can a linear key separate loop tokens from healthy tokens? (leave-one-problem-out, 9 folds) ==
layer  AUROC_fisher(mean, min fold)  AUROC_meandiff  M(sep in healthy-sigma)
    0   0.8525  0.6798          0.6385        3.13
    1   0.9378  0.8570          0.8192        3.91
    2   0.9804  0.9325          0.9292        5.55
    3   0.9803  0.9272          0.9433        7.49
    4   0.9829  0.9300          0.9519        8.43
    5   0.9846  0.9194          0.9537        9.11
    6   0.9899  0.9532          0.9719        11.38
    7   0.9867  0.9412          0.9688        12.64
    8   0.9873  0.9432          0.9712        13.74
    9   0.9926  0.9603          0.9768        15.79
   10   0.9943  0.9640          0.9871        20.41
   11   0.9933  0.9600          0.9884        23.50
   12   0.9931  0.9612          0.9839        23.45
   13   0.9972  0.9861          0.9868        22.20
   14   0.9980  0.9921          0.9894        23.04
   15   0.9960  0.9827          0.9857        18.61
   16   0.9960  0.9831          0.9786        15.42
   17   0.9967  0.9866          0.9785        14.33
   18   0.9965  0.9858          0.9772        13.26
   19   0.9955  0.9833          0.9777        12.60
   20   0.9946  0.9830          0.9724        11.83
   21   0.9944  0.9829          0.9726        11.81
   22   0.9937  0.9805          0.9734        12.27
   23   0.9930  0.9778          0.9696        11.54

== C. gate threshold, bound vs measured (held-out problems), standardized units ==
layer thr   m   Cantelli_bound  healthy_fire(test)  loop_fire(test)  approach_fire  approach_early/late  Scarf_bound  E[relu] healthy(test)
    7 6.32 6.32     0.0247           0.0017           0.7385         0.0700      0.003/0.137       0.0394        0.00158
   11 11.75 11.75     0.0072           0.0000           0.7856         0.0450      0.000/0.090       0.0213        0.00000
   15 9.31 9.31     0.0115           0.0000           0.8714         0.0639      0.001/0.127       0.0268        0.00000
   19 6.30 6.30     0.0246           0.0003           0.8817         0.0689      0.010/0.128       0.0395        0.00012
   22 6.13 6.13     0.0260           0.0003           0.8781         0.0728      0.009/0.137       0.0405        0.00011
strict threshold = 99.9th percentile of TRAIN healthy scores:
  layer  7 thr 4.85 sigma: healthy_fire(test) 0.0075  loop_fire(test) mean 0.820 (worst fold 0.417)  approach_fire 0.116
  layer 11 thr 4.58 sigma: healthy_fire(test) 0.0064  loop_fire(test) mean 0.944 (worst fold 0.750)  approach_fire 0.166
  layer 15 thr 4.25 sigma: healthy_fire(test) 0.0075  loop_fire(test) mean 0.953 (worst fold 0.785)  approach_fire 0.206
  layer 19 thr 4.08 sigma: healthy_fire(test) 0.0050  loop_fire(test) mean 0.935 (worst fold 0.718)  approach_fire 0.164
  layer 22 thr 4.19 sigma: healthy_fire(test) 0.0049  loop_fire(test) mean 0.925 (worst fold 0.690)  approach_fire 0.159

== D. published edit (rank-1, 64 columns) : how hard does it act on healthy vs loop tokens? ==
 layer 15
   healthy (pre-loop text)            n= 3600  |delta out|/|mlp out| median 0.251  mean 0.324   signed read-out c.h mean +0.560 sd 0.514
   healthy (edited-model solutions)   n= 2800  |delta out|/|mlp out| median 0.194  mean 0.263   signed read-out c.h mean +0.448 sd 0.470
   approach                           n= 1800  |delta out|/|mlp out| median 0.404  mean 0.489   signed read-out c.h mean +0.850 sd 0.635
   loop                               n= 3391  |delta out|/|mlp out| median 1.243  mean 1.192   signed read-out c.h mean +2.201 sd 0.765
   AUROC of edit strength |delta| as a loop detector: 0.956 ; of signed read-out: 0.952
   exposure ratio  mean|delta| healthy / mean|delta| loop = 0.25
 layer 19
   healthy (pre-loop text)            n= 3600  |delta out|/|mlp out| median 0.287  mean 0.395   signed read-out c.h mean +0.722 sd 0.883
   healthy (edited-model solutions)   n= 2800  |delta out|/|mlp out| median 0.244  mean 0.333   signed read-out c.h mean +0.560 sd 0.783
   approach                           n= 1800  |delta out|/|mlp out| median 0.406  mean 0.524   signed read-out c.h mean +1.037 sd 0.983
   loop                               n= 3391  |delta out|/|mlp out| median 1.552  mean 1.455   signed read-out c.h mean +3.091 sd 1.273
   AUROC of edit strength |delta| as a loop detector: 0.935 ; of signed read-out: 0.930
   exposure ratio  mean|delta| healthy / mean|delta| loop = 0.25

== E. slot cost and bias-free threshold ==
layer 15: quietest neuron = 0.35 of median contribution; energy share of quietest 1 / 8 / 64 neurons: 1.8e-05 / 1.7e-04 / 2.2e-03
   input norm mean 39.03 cv 0.015 | projection on mean direction: mean 1.000 cv 0.168  (|mean|/|x| = 0.554)
   detector with ideal bias : fires on healthy 0.0075, on loop 0.953 | mean |SwiGLU activation| healthy 0.0280 vs loop 27.02  -> leak ratio 0.0010
   detector with pseudo-bias: fires on healthy 0.0083, on loop 0.946 | mean |SwiGLU activation| healthy 0.0323 vs loop 26.23  -> leak ratio 0.0012
layer 19: quietest neuron = 0.33 of median contribution; energy share of quietest 1 / 8 / 64 neurons: 1.3e-05 / 2.1e-04 / 2.6e-03
   input norm mean 41.22 cv 0.027 | projection on mean direction: mean 1.000 cv 0.167  (|mean|/|x| = 0.574)
   detector with ideal bias : fires on healthy 0.0050, on loop 0.935 | mean |SwiGLU activation| healthy 0.0285 vs loop 15.94  -> leak ratio 0.0018
   detector with pseudo-bias: fires on healthy 0.0076, on loop 0.929 | mean |SwiGLU activation| healthy 0.0336 vs loop 15.04  -> leak ratio 0.0022
layer 15  (healthy second-moment matrix: 148 of 3584 eigen-directions above 1% of the top one)
   read-out vector                                         leak = mean|healthy| / mean|loop|   loop mean (test)   healthy mean  sd
   published edit read-out                                    0.2646                   1.00          0.251  0.224
   published, top-1 healthy dirs projected out                0.2075                   1.02          0.008  0.267
   published, top-16 healthy dirs projected out               0.2074                   1.03          0.021  0.254
   published, top-64 healthy dirs projected out               0.2336                   1.03          0.016  0.287
   published, top-256 healthy dirs projected out              0.2885                   1.03          0.009  0.354
   published, top-1024 healthy dirs projected out             0.4706                   1.01          0.028  0.674
   soft optimum: min healthy energy, fixed loop response      0.0625                   0.95          0.014  0.068
layer 19  (healthy second-moment matrix: 49 of 3584 eigen-directions above 1% of the top one)
   read-out vector                                         leak = mean|healthy| / mean|loop|   loop mean (test)   healthy mean  sd
   published edit read-out                                    0.2855                   1.00          0.224  0.277
   published, top-1 healthy dirs projected out                0.3022                   1.00          0.022  0.357
   published, top-16 healthy dirs projected out               0.2923                   1.03          0.021  0.351
   published, top-64 healthy dirs projected out               0.3696                   1.03         -0.014  0.442
   published, top-256 healthy dirs projected out              0.6214                   1.06         -0.042  0.697
   published, top-1024 healthy dirs projected out             0.6272                   1.03         -0.016  0.872
   soft optimum: min healthy energy, fixed loop response      0.0952                   0.93          0.019  0.103

== F. Final answers on easy questions, thinking OFF, greedy decoding ==
Run 1 (100 questions: 60 arithmetic + 40 simple facts): base acc 0.800, published edit 0.760; right->wrong 4, wrong->right 0; same text 0.940
Run 2 (300 arithmetic questions):
  base 0.777 | published edit 0.723 | gated, emulated with runtime hooks 0.773
  published edit vs base: right->wrong 19, wrong->right 3, same text 0.917, McNemar exact p = 0.0009
  gated vs base:          right->wrong 1,  wrong->right 0, same text 0.997
  loop detector (layer 15) fired on 79 of 8778 real prompt tokens (0.9%)
Pooled runs 1+2, published edit vs base: right->wrong 23, wrong->right 3, p = 0.0001
Not tested: whether the gated version still stops loops on MATH-500 with thinking on.

== G. 300 arithmetic questions, thinking OFF: all five versions ==
original model                                 acc 0.777  right->wrong  0  wrong->right  0  same text as original 1.000  p vs original 1.000
published fix                                  acc 0.723  right->wrong 19  wrong->right  3  same text as original 0.917  p vs original 0.001
soft AlphaEdit-like fix (no switch, baked in)  acc 0.767  right->wrong  7  wrong->right  4  same text as original 0.940  p vs original 0.549
switched published fix (emulated)              acc 0.773  right->wrong  1  wrong->right  0  same text as original 0.997  p vs original 1.000
switch + soft fix (emulated)                   acc 0.773  right->wrong  1  wrong->right  0  same text as original 0.997  p vs original 1.000
soft vs published: soft-right/published-wrong 16, published-right/soft-wrong 3, p 0.0044
switched vs soft: switched-right/soft-wrong 6, soft-right/switched-wrong 4, p 0.7539

== H. Loop test, thinking ON: start each model near the loop and generate 250 tokens (9 problems, 1 seed, ~1.7k-token context) ==
entry = start 400 chars before the first repeated line; escape = start 800 chars after it. repeat = share of new lines that copy an earlier line
original model                       entry: mean repeat 0.56, looping 5/9 | escape: mean repeat 0.83, looping 8/9, finished thinking 0/9 | all 18 starts: mean repeat 0.69, looping 13/18
published fix                        entry: mean repeat 0.22, looping 1/9 | escape: mean repeat 0.36, looping 3/9, finished thinking 2/9 | all 18 starts: mean repeat 0.29, looping 4/18
soft AlphaEdit-like fix              entry: mean repeat 0.31, looping 2/9 | escape: mean repeat 0.20, looping 1/9, finished thinking 2/9 | all 18 starts: mean repeat 0.25, looping 3/18
switched published fix (emulated)    entry: mean repeat 0.37, looping 3/9 | escape: mean repeat 0.36, looping 3/9, finished thinking 2/9 | all 18 starts: mean repeat 0.36, looping 6/18
paired Wilcoxon base vs edit: p = 0.0025
paired Wilcoxon base vs soft: p = 0.0014
paired Wilcoxon base vs gated: p = 0.0044
paired Wilcoxon edit vs soft: p = 0.9096
paired Wilcoxon edit vs gated: p = 0.2680
paired Wilcoxon soft vs gated: p = 0.5349
```
