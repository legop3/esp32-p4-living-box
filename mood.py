"""Mood-conditioned monologue, reusing the existing custom base and tokenizer."""
import argparse
import json
import random
import re
from pathlib import Path
import torch
import numpy as np
from transformers import LlamaForCausalLM
from custom import WORK, ROOT, DEVICE, tokenizer, amp

# Reuse existing special tokens, so no vocabulary resize or incompatible base.
MOODS={"happy":"<confident>","neutral":"<curious>","sad":"<unsure>"}
def mood(value):
    return "happy" if value>=0.30 else "sad" if value<=-0.30 else "neutral"

def transition(value,button):
    if button in ("+","-"):
        return max(-1.,min(1.,value*0.9+(0.38 if button=="+" else -0.38)))
    return value*0.85

def prompt(tok,label):
    return tok.encode("<bos>"+MOODS[label]+"<box>").ids

def rows():
    data=[json.loads(line) for line in (ROOT/"mood-thoughts.jsonl").read_text().splitlines() if line.strip()]
    train,val=[],[]
    rng=random.Random(42)
    for label in MOODS:
        subset=[r for r in data if r["mood"]==label]
        rng.shuffle(subset)
        n=max(1,len(subset)//5)
        val+=subset[:n]
        train+=subset[n:]
    return train,val

def batch(tok,items):
    examples=[]
    for row in items:
        p=prompt(tok,row["mood"])
        r=tok.encode(row["text"]).ids[:90]+[tok.token_to_id("<eos>")]
        examples.append((p+r,[-100]*len(p)+r))
    width=max(len(x) for x,_ in examples)
    pad=tok.token_to_id("<pad>")
    return dict(input_ids=torch.tensor([x+[pad]*(width-len(x)) for x,_ in examples],device=DEVICE),
                labels=torch.tensor([y+[-100]*(width-len(y)) for _,y in examples],device=DEVICE),
                attention_mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_ in examples],device=DEVICE))

def tune(args):
    torch.manual_seed(42)
    rng=random.Random(42)
    tok=tokenizer()
    model=LlamaForCausalLM.from_pretrained(WORK/"base").to(DEVICE)
    model.config.use_cache=False
    train,val=rows()
    print("Parameters:",sum(p.numel() for p in model.parameters()),"train:",len(train),"validation:",len(val),"device:",DEVICE,flush=True)
    replay=np.memmap(WORK/"train.bin",dtype="<u2",mode="r")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    scaler=torch.amp.GradScaler("cuda",enabled=DEVICE=="cuda")
    best=float("inf")
    stale=0
    for step in range(1,args.steps+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        with amp():
            loss=model(**batch(tok,rng.sample(train,min(args.batch,len(train))))).loss
            i=rng.randrange(len(replay)-128)
            x=torch.tensor(replay[i:i+128].astype("int64"),device=DEVICE).unsqueeze(0)
            language=model(x,labels=x).loss
            total=loss+0.25*language
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if step==1 or step%20==0 or step==args.steps:
            model.eval()
            with torch.no_grad(),amp():
                v=sum(model(**batch(tok,val[i:i+8])).loss.item()*len(val[i:i+8]) for i in range(0,len(val),8))/len(val)
            print(f"{step}/{args.steps} thought={loss.item():.3f} language={language.item():.3f} val={v:.3f}",flush=True)
            if v<best:
                best,stale=v,0
                model.save_pretrained(WORK/"mood")
            else:
                stale+=1
                if stale>=4: break

@torch.inference_mode()
def thought(model,tok,label,args,recent=()):
    ids=torch.tensor([prompt(tok,label)],device=DEVICE)
    eos=tok.token_to_id("<eos>")
    forbidden=[[tok.token_to_id(s)] for s in ["<pad>","<unk>","<bos>","<box>","<boot>","<yes>","<no>","<idle>","<curious>","<unsure>","<confident>"]]
    fallback=""
    for _ in range(args.attempts):
        out=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=40,min_new_tokens=4,do_sample=True,temperature=args.temperature,top_p=.9,repetition_penalty=1.12,no_repeat_ngram_size=3,eos_token_id=eos,pad_token_id=tok.token_to_id("<pad>"),bad_words_ids=forbidden,use_cache=True)
        raw=tok.decode(out[0,ids.shape[1]:].tolist(),skip_special_tokens=True).strip()
        # Prefer a complete short thought, not an unfinished paragraph.
        sentences=re.findall(r"[^.!?]+[.!?]",raw)
        text=sentences[0].strip() if sentences else raw.split("\n")[0].strip()
        if not text or text.casefold() in {x.casefold() for x in recent}: continue
        if sentences and len(text.split())>=3: return text
        fallback=text
    return fallback

def load():
    tok=tokenizer()
    if not (WORK/"mood"/"config.json").exists(): raise SystemExit("Run mood.py tune first.")
    return LlamaForCausalLM.from_pretrained(WORK/"mood").to(DEVICE).eval(),tok

def sample(args):
    model,tok=load()
    for label in MOODS:
        print("\n"+label.upper())
        recent=[]
        for i in range(args.count):
            torch.manual_seed(args.seed+i)
            text=thought(model,tok,label,args,recent)
            print(text or "[no thought]")
            recent.append(text)

def play(args):
    model,tok=load()
    path=WORK/"mood-state.json"
    state=json.loads(path.read_text()) if path.exists() and not args.reset else {}
    value=max(-1.,min(1.,float(state.get("mood",0.))))
    recent=state.get("recent",[])[-24:]
    def save():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"mood":value,"recent":recent},indent=2))
        tmp.replace(path)
    while True:
        label=mood(value)
        text=thought(model,tok,label,args,recent)
        if args.show_mood: print(f"[{label} {value:+.2f}]")
        print("Box:",text or "[no new thought]",flush=True)
        if text: recent=(recent+[text])[-24:]
        save()
        while True:
            c=input("[+] happier  [-] sadder  [Enter] next thought  [q] quit: ").strip()
            if c in ("+","-","=","","q"): break
        if c=="q": break
        value=transition(value,"+" if c=="=" else c)
        save()

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("tune")
    t.add_argument("--steps",type=int,default=160)
    t.add_argument("--batch",type=int,default=8)
    t.add_argument("--lr",type=float,default=5e-5)
    for name in ("sample","play"):
        a=sub.add_parser(name)
        a.add_argument("--temperature",type=float,default=.75)
        a.add_argument("--attempts",type=int,default=3)
        if name=="sample":
            a.add_argument("--count",type=int,default=8)
            a.add_argument("--seed",type=int,default=42)
        else:
            a.add_argument("--reset",action="store_true")
            a.add_argument("--show-mood",action="store_true")
    args=p.parse_args()
    globals()[args.cmd](args)
if __name__=="__main__":
    main()
