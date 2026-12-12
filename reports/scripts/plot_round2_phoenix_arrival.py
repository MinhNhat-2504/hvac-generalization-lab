"""Plot paired zone-arrival diagnostic gaps from the completed analysis."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parents[2]/"experiments/round2/r2_followup_20261211/replay/arrival"
report=json.loads((out/"findings.json").read_text())
groups=[]
for building,arms in report["results"].items():
    zones=sorted({e["zone"] for e in arms["g_m1_r2"]["selected_zone_arrivals"]})
    for zone in zones:
        groups.append((building,zone))
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,metric,title in zip(axes,["pre30_gap_k","first60_gap_k"],["30 minutes before zone arrival","First 60 minutes after zone arrival"]):
    for offset,arm,label,color in [(-.18,"hot_loop_full","Hot Loop Full","#666666"),(.18,"g_m1_r2","M1+R2","#1f6bb8")]:
        values=[]
        for building,zone in groups:
            events=[e for e in report["results"][building][arm]["selected_zone_arrivals"] if e["zone"]==zone]
            values.append(statistics.mean(e[metric] for e in events))
        ax.bar([i+offset for i in range(len(groups))],values,width=.34,label=label,color=color)
    ax.set_xticks(range(len(groups)),[b[-4:]+"\n"+z.replace("room_","room ") for b,z in groups],fontsize=8)
    ax.set_title(title,fontsize=10)
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Mean temperature above cooling bound (K)")
axes[1].legend(fontsize=8)
fig.text(.5,.015,"Paired exposed cases; 13–16 matched days per zone. Temperature gaps are diagnostic proxies.",ha="center",fontsize=8)
fig.tight_layout(rect=[0,.05,1,1])
fig.savefig(out/"zone_arrival_comparison.png",dpi=170)
fig.savefig(out/"zone_arrival_comparison.pdf")
plt.close(fig)
print("Wrote paired zone-arrival figure")
