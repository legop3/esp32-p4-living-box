"""Small persistent online linear preference model; portable to C."""
import json
import math
import re
from pathlib import Path

def features(text):
    words=re.findall(r"[a-z]+",text.lower())
    # Generalize across word combinations and broad style, not exact replies.
    f={"style:question" if text.rstrip().endswith("?") else "style:statement",
       "length:"+str(min(4,len(words)//6))}
    f.update("word:"+w for w in words if len(w)>3)
    f.update("pair:"+a+" "+b for a,b in zip(words,words[1:]))
    return f

class Preferences:
    def __init__(self,path):
        self.path=Path(path)
        self.weights=json.loads(self.path.read_text()) if self.path.exists() else {}
    def score(self,text):
        f=features(text)
        return 0.8*math.tanh(sum(self.weights.get(k,0.0) for k in f)/math.sqrt(len(f)))
    def update(self,text,reward):
        f=features(text)
        prediction=math.tanh(sum(self.weights.get(k,0.0) for k in f)/math.sqrt(len(f)))
        for k in f:
            self.weights[k]=max(-3,min(3,self.weights.get(k,0.0)+0.35*(reward-prediction)/math.sqrt(len(f))))
        # Bound storage and avoid unbounded accumulation.
        self.weights=dict(sorted(self.weights.items(),key=lambda x:abs(x[1]),reverse=True)[:2048])
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.weights))
        tmp.replace(self.path)
