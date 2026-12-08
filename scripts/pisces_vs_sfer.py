"""PISCES vs measured SFER nutrients by bottom-depth class (coastal check (a), stage 2; your note 2026-12-04).

Inputs in one folder: pisces_v3.npz (scripts/pisces_features.py; normalised log PISCES at each sample's
coarse cell and UTC day) and sfer.csv.gz (the matched SFER evaluation set), plus an ETOPO1 CSV for depth:
    curl -o etopo_fl.csv "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?altitude%5B(23.5):1:(28.5)%5D%5B(-84.5):1:(-79.0)%5D"
Measured values are log-transformed (floor 0.01 uM). Spearman / Pearson are invariant to PISCES's
normalisation. Writes <dir>/pisces_vs_sfer_by_depth.csv.

    python scripts/pisces_vs_sfer.py ../eval_results/stage2_n1 etopo_fl.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from scipy.interpolate import RegularGridInterpolator
D, ETOPO = sys.argv[1], sys.argv[2]
z=np.load(os.path.join(D, "pisces_v3.npz"),allow_pickle=True)
P=pd.DataFrame({"key":z["key"],"p_po4":z["pisces/po4"][:,0],"p_no3":z["pisces/no3"][:,0]})
s=pd.read_csv(os.path.join(D, "sfer.csv.gz"),dtype={"lat":str,"lon":str})
s["key"]=s["lat"]+"|"+s["lon"]+"|"+s["time_utc"]
m=s.merge(P,on="key",how="left")
print("SFER samples", len(s), "in the PISCES key list", int(m.key.isin(P.key).sum()), "with PISCES", int(m.p_po4.notna().sum()))
e=pd.read_csv(ETOPO,skiprows=[1])
la=np.sort(e.latitude.unique()); lo=np.sort(e.longitude.unique())
g=e.pivot(index="latitude",columns="longitude",values="altitude").loc[la,lo].to_numpy()
f=RegularGridInterpolator((la,lo),g,method="nearest")
m["depth"]=-f(np.c_[m.lat.astype(float),m.lon.astype(float)])
bins=[-1e9,10,20,50,200,1e9]; labs=["<10 m (incl. land cells)","10-20 m","20-50 m","50-200 m",">200 m"]
m["dc"]=pd.cut(m.depth,bins,labels=labs)
rows=[]
for var in ["po4","no3"]:
    x=m[[var,"p_"+var,"dc","depth","year"]].dropna(subset=[var])
    for lab,g2 in [("all",x)]+[(l,x[x.dc==l]) for l in labs]:
        n_all=len(g2); g3=g2.dropna(subset=["p_"+var])
        y=np.log(np.clip(g3[var].to_numpy(float),0.01,None)); p=g3["p_"+var].to_numpy(float)
        r=pearsonr(p,y)[0] if len(g3)>5 else np.nan; rho=spearmanr(p,y)[0] if len(g3)>5 else np.nan
        rows.append({"variable":var,"depth_class":lab,"samples":n_all,"with_pisces":len(g3),"share_with_pisces":len(g3)/max(n_all,1),
                     "spearman":rho,"pearson_log":r,"r2_log_linear":r*r if r==r else np.nan,
                     "median_measured":float(np.median(g2[var])) if n_all else np.nan})
out=pd.DataFrame(rows); pd.set_option("display.width",200)
print(out.to_string(index=False,float_format=lambda v:f"{v:.3f}"))
out.to_csv(os.path.join(D, "pisces_vs_sfer_by_depth.csv"),index=False)
