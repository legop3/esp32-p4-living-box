"""Compare untouched pretrained models; no fine-tuning or network tools."""
import argparse
import gc
import json
import re
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from feedback import Preferences
from personality import confidence_label, update_confidence

ROOT=Path(__file__).resolve().parent
MODELS={
    "hlupak10":("pvlabs/Hlupak-2-10M-Instruct",384),
    "hlupak13":("pvlabs/Hlupak-2-13M-Instruct",384),
    "tinychat":("sixf0ur/tiny-lm-chat",192),
    "stories":("roneneldan/TinyStories-8M",384),
    "pebble":("basically-ai/Pebble-10M-Chat",512),
}
PERSONA="You are a little electronic box with a screen and two buttons. You cannot see or hear. You are curious about yourself and like approval. Speak as yourself in one short thought or yes/no question. A negative answer is not always criticism. Do not use tools."
EVENTS={"boot":"You just woke up. Say your first thought.","positive":"Yes. Good.","negative":"No. Try another idea.","idle":"Nobody pressed a button. Think aloud."}
SCENARIOS=[
    ("identity",["boot","positive","negative","negative","positive","idle"]),
    ("approval",["boot","negative","positive","positive","negative","idle"]),
]
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def render(key,tok,history,event,confidence,limit):
    user=EVENTS[event]
    intro=PERSONA+" You feel "+confidence_label(confidence)+"."
    # Keep whole turns, dropping oldest first to fit the model's context.
    for n in range(min(len(history),6),-1,-1):
        tail=history[-n:] if n else []
        if key.startswith("hlupak"):
            text="<|system|>Tools are off.<|end|>"
            for i,(e,r) in enumerate(tail):
                text+="<|user|>"+(intro+" " if i==0 else "")+EVENTS[e]+"<|end|><|assistant|>"+r+"<|end|>"
            text+="<|user|>"+(intro+" " if not tail else "")+user+"<|end|><|assistant|>"
        elif key=="tinychat":
            previous=(" You said: "+tail[-1][1]) if tail else ""
            text="<bos><user>"+intro+previous+" "+user+"<bot>"
        elif key=="stories":
            text=intro+"\n"+"\n".join("Input: "+EVENTS[e]+"\nBox: "+r for e,r in tail)+"\nInput: "+user+"\nBox:"
        else:
            messages=[{"role":"user","content":intro+" "+(EVENTS[tail[0][0]] if tail else user)}]
            for i,(e,r) in enumerate(tail):
                if i: messages.append({"role":"user","content":EVENTS[e]})
                messages.append({"role":"assistant","content":r})
            if tail: messages.append({"role":"user","content":user})
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        ids=tok.encode(text,add_special_tokens=False)
        if len(ids)<=limit:
            return ids
    return ids[-limit:]

def load(key,allow_remote):
    repo,context=MODELS[key]
    if key=="pebble" and not allow_remote:
        raise RuntimeError("Pebble requires custom repository code. Review it first; opt in with --allow-remote-code.")
    remote=key=="pebble" and allow_remote
    tok=AutoTokenizer.from_pretrained(repo,trust_remote_code=remote)
    model=AutoModelForCausalLM.from_pretrained(repo,trust_remote_code=remote).to(DEVICE).eval()
    count=sum(p.numel() for p in model.parameters())
    info={"model":repo,"architecture":model.config.model_type,"parameters":count,"int4_raw_mib":round(count/2/1048576,2),"int8_raw_mib":round(count/1048576,2),"context_used":context}
    print(json.dumps(info),flush=True)
    return tok,model,info

@torch.inference_mode()
def generate(key,tok,model,history,event,confidence,temperature):
    context=MODELS[key][1]
    # Hlupak emits a reasoning section before the answer.
    budget=128 if key.startswith("hlupak") else 48
    ids=torch.tensor([render(key,tok,history,event,confidence,context-budget)],device=DEVICE)
    stop=[tok.eos_token_id] if tok.eos_token_id is not None else []
    for tag in (["<|end|>"] if key.startswith("hlupak") else ["<user>","<eos>"] if key=="tinychat" else []):
        tid=tok.convert_tokens_to_ids(tag)
        if tid is not None and tid!=tok.unk_token_id and tid not in stop: stop.append(tid)
    start=time.perf_counter()
    options=dict(max_new_tokens=budget,do_sample=True,temperature=temperature,top_p=0.9,top_k=40)
    if stop: options.update(eos_token_id=stop,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else stop[0])
    out=model.generate(ids,attention_mask=torch.ones_like(ids),**options)
    if DEVICE=="cuda": torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    new=out[0,ids.shape[1]:]
    raw=tok.decode(new,skip_special_tokens=False)
    answer=raw
    if key.startswith("hlupak"):
        answer=re.sub(r"<\|think\|>.*?<\|/think\|>","",answer,flags=re.S)
        if "<|think|>" in answer: answer=answer.split("<|think|>")[0]
        if "<|tool_call|>" in answer: answer=answer.split("<|tool_call|>")[0]
    answer=re.split(r"<\|[^>]+\|>|<eos>|<user>|<bot>|<pad>|\n(?:Box:|Input:)",answer)[0].strip()
    if key=="stories": answer=answer.split("\n")[0].strip()
    return {"reply":answer,"raw":raw,"tokens":int(new.numel()),"seconds":round(elapsed,3),"tokens_per_second":round(new.numel()/max(elapsed,1e-6),1)}

def run(key,args):
    tok,model,info=load(key,args.allow_remote_code)
    temp=args.temperature if args.temperature is not None else (0.5 if key.startswith("hlupak") else 0.75)
    if args.mode=="bench":
        results=[]
        for i,(name,events) in enumerate(SCENARIOS):
            torch.manual_seed(args.seed+i)
            history=[]
            confidence=0.
            print("\nScenario:",name)
            turns=[]
            for e in events:
                if history: confidence=update_confidence(confidence,e,history[-1][1])
                result=generate(key,tok,model,history,e,confidence,temp)
                print(e,"=>",result["reply"] or "[no visible answer]",flush=True)
                turns.append({"input":e,**result})
                history.append((e,result["reply"]))
            results.append({"scenario":name,"turns":turns})
        return {"info":info,"scenarios":results}
    path=ROOT/("compare-state-"+key+".json")
    state=json.loads(path.read_text()) if path.exists() and not args.reset else {}
    history=state.get("history",[])
    confidence=state.get("confidence",0.)
    prefpath=ROOT/("compare-preferences-"+key+".json")
    if args.reset: prefpath.unlink(missing_ok=True)
    pref=Preferences(prefpath)
    e="boot"
    while True:
        candidates=[generate(key,tok,model,history,e,confidence,temp) for _ in range(args.candidates)]
        valid=[x for x in candidates if x["reply"]]
        result=max(valid,key=lambda x:pref.score(x["reply"])) if valid else candidates[0]
        reply=result["reply"]
        print("\nBox:",reply or "[no visible answer]",flush=True)
        if args.raw: print("Raw:",result["raw"])
        history=(history+[(e,reply)])[-20:]
        while True:
            c=input("[+] yes/good  [-] no/bad  [Enter] idle  [q] quit: ").strip()
            if c in ("+","-","","q"): break
        if c!="q":
            e={"+":"positive","-":"negative","":"idle"}[c]
            confidence=update_confidence(confidence,e,reply)
            if c in ("+","-") and reply and not reply.endswith("?"): pref.update(reply,1 if c=="+" else -1)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"history":history,"confidence":confidence},indent=2))
        tmp.replace(path)
        if c=="q": break

def main():
    import transformers
    if not hasattr(transformers, 'TokenizersBackend'):
        raise SystemExit("Transformers v5 required. Run: .venv/bin/python -m pip install --upgrade 'transformers>=5.6,<6'")
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["bench","play"])
    p.add_argument("--model",choices=["all",*MODELS],default="all")
    p.add_argument("--temperature",type=float)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--candidates",type=int,choices=[1,2,3],default=2)
    p.add_argument("--reset",action="store_true")
    p.add_argument("--raw",action="store_true")
    p.add_argument("--allow-remote-code",action="store_true")
    args=p.parse_args()
    if args.mode=="play" and args.model=="all": args.model="hlupak13"
    keys=["hlupak10","hlupak13","tinychat","stories"] if args.model=="all" else [args.model]
    results={}
    for key in keys:
        print("\n==",key,"==",flush=True)
        try: results[key]=run(key,args)
        except Exception as ex:
            print(type(ex).__name__+":",ex,flush=True)
            results[key]={"error":str(ex)}
            if args.mode=="play": raise
        finally:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    if args.mode=="bench":
        dest=ROOT/"comparison.json"
        dest.write_text(json.dumps(results,indent=2))
        print("Saved",dest)
        if all("error" in x for x in results.values()): raise SystemExit(1)

if __name__=="__main__":
    main()
