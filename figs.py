import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint
plt.rcParams.update({"font.family":"serif","font.serif":["Crimson Text","DejaVu Serif"],"mathtext.fontset":"cm","axes.formatter.use_mathtext":True,
  "font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6})
INK="#2b2118"; OX="#7a2e1e"; GREY="#9c8b74"
o=json.load(open("results.json")); df=pd.read_csv("results_by_host.csv")
T={r["group"]:r for r in o["table"]}

# Fig 1: gone share by group
fig,ax=plt.subplots(figsize=(4.6,2.3))
labels=["Show HN, AI","Show HN, non-AI","YC 2024, AI","YC 2024, other"]
keys=["hn_ai","hn_control","yc_ai","yc_other"]
vals=[T[k]["gone"]*100 for k in keys]; lo=[(T[k]["gone"]-T[k]["gone_lo"])*100 for k in keys]; hi=[(T[k]["gone_hi"]-T[k]["gone"])*100 for k in keys]
cols=[OX,GREY,OX,GREY]
y=np.arange(len(keys))[::-1]
ax.barh(y,vals,xerr=[lo,hi],color=cols,height=0.55,error_kw=dict(ecolor=INK,lw=0.7,capsize=2))
for yi,v,k,hh in zip(y,vals,keys,hi): ax.text(v+hh+1.2,yi,f"{v:.1f}%  (n={T[k]['denom']:,})",va="center",fontsize=8,color=INK)
ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0,60); ax.set_xlabel("Share gone by December 2026 (%), 95% Wilson interval")
fig.tight_layout(); fig.savefig("paper/fig1_gone.pdf"); fig.savefig("paper/fig1_gone.png",dpi=220)

# Fig 2: by launch points
h=df[df.group.isin(["hn_ai","hn_control"])&(df.final!="INDETERMINATE")].copy()
h["pts"]=pd.to_numeric(h.points,errors="coerce").fillna(0)
h["band"]=pd.cut(h.pts,[-1,2,5,20,100,1e6],labels=["1–2","3–5","6–20","21–100","100+"])
fig,ax=plt.subplots(figsize=(4.6,2.3))
w=0.38
for i,(g,c,lab) in enumerate([("hn_ai",OX,"AI"),("hn_control",GREY,"non-AI")]):
    t=h[h.group==g].groupby("band",observed=True).agg(k=("final",lambda s:(s=="DEAD").sum()),n=("final","size"))
    p=t.k/t.n*100; ci=np.array([proportion_confint(k,n,method="wilson") for k,n in zip(t.k,t.n)])*100
    x=np.arange(len(t))+(i-0.5)*w
    ax.bar(x,p,w,color=c,label=lab,yerr=[p-ci[:,0],ci[:,1]-p],error_kw=dict(ecolor=INK,lw=0.6,capsize=1.5))
ax.set_xticks(np.arange(5)); ax.set_xticklabels(["1–2","3–5","6–20","21–100","100+"])
ax.set_xlabel("Hacker News points at launch"); ax.set_ylabel("Gone (%)"); ax.legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig("paper/fig2_points.pdf"); fig.savefig("paper/fig2_points.png",dpi=220)

# Fig 3: by launch month
fig,ax=plt.subplots(figsize=(4.6,2.2))
for g,c,lab in [("hn_ai",OX,"AI"),("hn_control",GREY,"non-AI")]:
    t=df[(df.group==g)&(df.final!="INDETERMINATE")].copy(); t["m"]=pd.to_datetime(t.date).dt.month
    p=t.groupby("m").final.apply(lambda s:(s=="DEAD").mean()*100)
    ax.plot(p.index,p.values,marker="o",ms=3,lw=1.1,color=c,label=lab)
ax.set_xticks(range(1,13)); ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
ax.set_xlabel("Launch month, 2024"); ax.set_ylabel("Gone (%)"); ax.set_ylim(20,55); ax.legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig("paper/fig3_month.pdf"); fig.savefig("paper/fig3_month.png",dpi=220)

# Fig 4: social card (for X / site)
fig=plt.figure(figsize=(8,4.2),facecolor="#f4ecdb"); ax=fig.add_axes([0,0,1,1]); ax.axis("off"); ax.set_facecolor("#f4ecdb")
ax.text(0.06,0.86,"THE AI PRODUCT GRAVEYARD",fontsize=13,color=OX,family="serif")
ax.text(0.06,0.62,"4 in 10",fontsize=60,color=INK,family="serif")
ax.text(0.06,0.47,"AI products launched on Show HN in 2024 are gone.",fontsize=15,color=INK,family="serif")
ax.text(0.06,0.38,f"{T['hn_ai']['gone']*100:.1f}% of {T['hn_ai']['denom']:,} AI products vs {T['hn_control']['gone']*100:.1f}% of non-AI products launched the same days.",fontsize=10.5,color="#5e4b38",family="serif")
ax.text(0.06,0.10,"Kanesh Research · pre-registered study · data and code open · github.com/fsuaterdogan",fontsize=9.5,color="#5e4b38",family="serif")
fig.savefig("paper/card.png",dpi=200,facecolor="#f4ecdb")
print("ok")
