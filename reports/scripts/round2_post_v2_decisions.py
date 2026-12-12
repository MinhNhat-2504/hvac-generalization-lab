"""Outcome branches and a proposed PUBLIC safety-history tracker. No rollout launch."""
import argparse,math
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205'
def classify(review):
    cases=review.get('cases',[])
    if len(cases)!=10:return dict(branch='incomplete',next='Wait; no interpretation from partial means')
    groups={}
    for c in cases:
        for side in ('reference','candidate'):
            assert all(math.isfinite(c[side][k]) for k in ('loss','comfort'))
        groups.setdefault(c['weather'].split('_')[0],[]).append(c)
    assert len(groups)==5 and all(len(v)==2 for v in groups.values())
    deltas={k:100*(sum(x['candidate']['loss'] for x in v)/sum(x['reference']['loss'] for x in v)-1) for k,v in groups.items()}
    if review['passed'] and all(x<=0 for x in deltas.values()):return dict(branch='promising_all_screen_climates',next='Prepare6full-training packages for per-upload user approval; first measure1shard runtime. Leaderboard only after full evaluation/parity/runtime checks.',climate_change_percent=deltas)
    if all(x>=0 for x in deltas.values()):return dict(branch='no_climate_improvement',next='Single-case RECOVERY diagnosis before any further sweep; preserve failed evidence.',climate_change_percent=deltas)
    if any(x<=-1 for x in deltas.values()) and any(x>2 for x in deltas.values()):return dict(branch='heterogeneous',next='Evaluate proposed causal safety-history fallback as NEW candidate; no retrospective routing of these cases.',climate_change_percent=deltas)
    return dict(branch='inconclusive',next='Inspect comfort/case/morning gates; do not force success/failure narrative or start tuning.',climate_change_percent=deltas)
class SafetyFallbackTracker:
    """Prototype only. Inspect own past safety actions, latch AFTER first window closes."""
    def __init__(self):self.reset()
    def reset(self):self.window=None;self.steps=0;self.safety=0;self.seen=set();self.fallback=False;self.receipts=[]
    def observe(self,hour,weekday,people,comfort_mode,safety_on):
        kind=None
        if people<=0 and not comfort_mode:kind='weekend' if weekday>=5 else ('night' if hour>=18 or hour<6 else None)
        if kind!=self.window:
            if self.window is not None and self.window not in self.seen:
                minimum=144 if self.window=='weekend' else 48
                eligible=self.steps>=minimum;trigger=eligible and self.safety>=24 and self.safety/self.steps>=.25
                self.fallback |= trigger;self.receipts.append(dict(window=self.window,steps=self.steps,safety_steps=self.safety,eligible=eligible,trigger=trigger))
                if eligible:self.seen.add(self.window)
            self.window=kind;self.steps=self.safety=0
        if kind is not None and kind not in self.seen:self.steps+=1;self.safety+=int(bool(safety_on))
        return self.fallback
def main():
    path=OUT/'primary_review.json'
    b.write(OUT/'decision.json',classify(b.read(path)) if path.exists() else dict(branch='incomplete',next='Wait for complete10case review'))
if __name__=='__main__':main()
