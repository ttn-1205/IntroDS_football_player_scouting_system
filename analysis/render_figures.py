"""Render publication figures from the cited frozen tables and approved analyses."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "code"))

from pipeline_paths import RUNS, TRANSFER_RUN

HERE = RUNS / "report_analysis"
OUT = HERE / "figures" / "rewritten"
GAP = RUNS / "gap_study"
TF = TRANSFER_RUN
TEAL, ORANGE, NAVY, GRAY = "#087e84", "#ab462b", "#15354b", "#b9cbd3"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": NAVY, "text.color": NAVY})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=220, bbox_inches="tight", pad_inches=.12, facecolor="white")
    plt.close(fig)


def flow(name, nodes, arrows):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, y, w, h, label, number in nodes:
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.015,rounding_size=0.025",
                                    linewidth=0, facecolor="#e6f0f3"))
        ax.text(x, y+.028, label, ha="center", va="center", size=11)
        ax.text(x, y-.042, number, ha="center", va="center", size=15, weight="bold")
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#648393", linewidth=1.5))
    save(fig, name)


def cohorts():
    flow("squad_gap_cohort", [
        (.5, .865, .70, .16, "Recruitment-report records", "595"),
        (.5, .62, .70, .16, "Matched report records", "380"),
        (.5, .375, .70, .16, "Distinct eligible reported positions", "344"),
        (.5, .13, .70, .16, "Evaluated club-season-position cases", "1,546")],
        [((.5, top), (.5, bot)) for top, bot in ((.765,.72),(.52,.475),(.275,.23))])
    flow("transfer_fit_cohort", [
        (.5,.85,.66,.20,"Candidate recorded club changes","8,816"),
        (.5,.52,.66,.20,"Moves with an eligible rating outcome","3,381"),
        (.26,.16,.40,.20,"Mature refit moves","2,004"),
        (.74,.16,.40,.20,"Mature 2025/26 test moves","584")],
        [((.5,.73),(.5,.64)),((.5,.40),(.26,.28)),((.5,.40),(.74,.28))])


def squad_positions():
    historical = pd.read_csv(GAP / "eda/support_position.csv").set_index("position")
    result = pd.read_csv(GAP / "models/roles.csv").query(
        "year == 2026 and length == 5 and family == 'pooled' and method == 'last'").set_index("position")
    order = (historical.positives/historical.rows).sort_values().index
    historical, result = historical.loc[order], result.loc[order]
    fig, (a,b) = plt.subplots(1,2,figsize=(10,4.8), layout="constrained")
    values = 100*historical.positives/historical.rows
    a.barh(order, values, color=TEAL)
    for y, (value, row) in enumerate(zip(values,historical.itertuples())):
        a.text(value+.7,y,f"{int(row.positives)}/{int(row.rows)}",va="center",size=8)
    a.set(xlim=(0,62),xlabel="Reported share (%)",title="Historical reporting")
    b.barh(order,result.tp,color=TEAL,label="Reported and flagged")
    b.barh(order,result.fp,left=result.tp,color=GRAY,label="Unreported and flagged")
    b.plot(result.positive,order,"|",ms=13,mew=2.5,color=ORANGE,label="All reported")
    b.set(xlim=(0,34),xlabel="Cases",title="Provisional model decisions")
    b.legend(loc="lower right",fontsize=8,frameon=False)
    for ax in (a,b):
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
    save(fig,"squad_gap_positions")


def ranges(frame, names, means, low, high, xlabel, name, labels=None):
    fig, ax = plt.subplots(figsize=(8, max(2.7,.34*len(frame)+.75)), layout="constrained")
    y = np.arange(len(frame))
    ax.axvline(0,color="#758a96",linewidth=1)
    ax.hlines(y,low,high,color=TEAL,linewidth=2)
    ax.scatter(means,y,color=TEAL,s=26,zorder=3)
    for yi, value in zip(y, means):
        ax.text(1.03,yi,f"{value:+.3f}" if labels is None else labels[yi],
                transform=ax.get_yaxis_transform(),va="center",size=9,clip_on=False)
    ax.set(yticks=y,yticklabels=names,xlabel=xlabel)
    ax.grid(axis="y",alpha=.14)
    save(fig,name)


def squad_specs():
    source = pd.read_csv(GAP / "models/controls.csv").pivot(index="variant",columns=["year","length"],values="macro")
    names = {"expanded":"All 15 action rates","combined":"Combined 180 days","unmasked":"Retain ambiguous cases",
             "basic":"Chances and interceptions","W3":"Percentile deficit","W1":"Below lower quartile",
             "volume":"Restore shots and box touches","no_june":"Exclude June reports","compact":"Omit rating percentile",
             "no_depth":"Omit depth and dispersion","coach":"League, position and coach/team",
             "lineup":"League, position and lineup/role","ten":"Latest ten matches","context":"League and position"}
    delta = source.loc[list(names)].subtract(source.loc["combined"])
    stats = pd.DataFrame(dict(mean=delta.mean(axis=1),lo=delta.min(axis=1),hi=delta.max(axis=1))).sort_values("mean")
    ranges(stats,[names[key] for key in stats.index],stats["mean"],stats.lo,stats.hi,
           "Change in macro F1","squad_gap_specifications")


def transfer_rejections():
    rows = pd.read_csv(TF / "final_f2/test.csv").query("id=='Boost-1' and design=='F2'").set_index("scheme").loc[["I1","I2"]]
    fig, axes = plt.subplots(1,2,figsize=(9,2.5),layout="constrained")
    for ax, key, label, n, color in zip(axes,["tn","fn"],["Correct rejections","Incorrect rejections"],
                                       [177,407],[TEAL,ORANGE]):
        values = 100*rows[key]/n
        ax.barh(["Uniform","Balanced"],values,color=color,height=.49)
        ax.invert_yaxis()
        for i,value in enumerate(values):
            ax.text(value+.8,i,f"{int(rows.iloc[i][key])} ({value:.1f}%)",va="center")
        ax.set(xlim=(0,48),xlabel="Share of outcome group (%)",title=label)
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    save(fig,"transfer_fit_rejections")


def weakness_specs():
    rows = pd.read_csv(TF / "final_f2/roles.csv").query("stage == 'test'").sort_values("delta_macro_f1")
    saved = pd.read_csv(TF / "final_f2/validation.csv").set_index(["id", "scheme"])
    names = []
    for row in rows.itertuples():
        settings = json.loads(saved.loc[(row.id, row.scheme), "parameters"])
        family = row.id.split("-")[0]
        if settings and family == "Ridge":
            family += f" α={settings['alpha']:,}"
        elif settings:
            family = f"Boosting {settings['max_leaf_nodes']} leaves, L2 {settings['l2_regularization']}"
        else:
            family = ("Boosting" if family == "Boost" else family) + " default"
        names.append(f"{family} · { {'I1':'uniform','I2':'balanced'}[row.scheme] }")
    v = rows.delta_macro_f1
    ranges(rows,names,v,v,v,"Change in macro F1 from F2 to F3","transfer_fit_weakness")

def heatmaps():
    palette = matplotlib.colormaps["RdBu"].copy()
    palette.set_bad("#dedede")
    for method in ("pearson","spearman"):
        corr = pd.read_csv(TF/"eda"/(method+".csv"),index_col=0)
        short = [s.removeprefix("C_coach_") if s.startswith("C_coach_") else s for s in corr.columns]
        fig, ax = plt.subplots(figsize=(13,12),layout="constrained")
        image = ax.imshow(corr,vmin=-1,vmax=1,cmap=palette,interpolation="nearest")
        ax.set(xticks=np.arange(len(corr)), yticks=np.arange(len(corr)), xticklabels=short, yticklabels=short)
        ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,labelsize=6,length=0)
        plt.setp(ax.get_xticklabels(),rotation=90)
        fig.colorbar(image,ax=ax,label="Correlation",shrink=.7)
        save(fig,"transfer_fit_"+method)


def attributions():
    labels = {"half_W2":"Below-median share", "half_rating_pct":"Rating percentile",
              "xi_role_start_share":"Lineup start share","half_main_share":"Leading starter share","coach_xg":"Coach expected goals"}
    coeff = pd.read_csv(HERE/"squad_gap_logistic_terms.csv").query("role == 'all'")
    fig, ax = plt.subplots(figsize=(8,3.0), layout="constrained")
    y = np.arange(len(labels))
    for model, label, color, jitter in (("shared","Shared logistic",TEAL,-.12),("pooled","Role-adjusted logistic",ORANGE,.12)):
        v = coeff.query("model == @model").set_index("feature").loc[list(labels)]
        ax.scatter(v.change_log_odds,y+jitter,color=color,label=label)
    ax.set(yticks=y, yticklabels=list(labels.values()), xlabel="Change in fitted log-odds per training standard deviation")
    ax.axvline(0,color=GRAY)
    ax.legend(frameon=False,fontsize=8)
    save(fig,"squad_gap_logistic")
    effects = pd.read_csv(HERE/"squad_gap_additive_effects.csv")
    fig, axes = plt.subplots(1,3,figsize=(9.8,2.6),sharey=True,layout="constrained")
    for ax, key in zip(axes,list(labels)[:3]):
        data=effects[effects.feature==key]
        ax.plot(data.value,data.log_odds_change,color=TEAL,linewidth=2)
        ax.axhline(0,color=GRAY,linewidth=1)
        ax.set(xlabel=labels[key])
    axes[0].set(ylabel="Log-odds change")
    save(fig,"squad_gap_additive")
    for project in ("squad_gap","transfer_fit"):
        stats=pd.read_csv(HERE/(project+"_permutations.csv")).groupby(["model","group"]).delta.agg(
            mean="mean",lo=lambda d:d.quantile(.025),hi=lambda d:d.quantile(.975)).reset_index()
        naming = {"shared":"Shared logistic","pooled":"Role-adjusted logistic","gam":"Additive",
                  "F2 I1":"F2 uniform","F2 I2":"F2 balanced","F3 I1":"F3 uniform","F3 I2":"F3 balanced"}
        desc = [naming[m]+" · "+g.replace("_"," ") for m,g in zip(stats.model,stats.group)]
        ranges(stats,desc,stats["mean"],stats.lo,stats.hi,
               "Drop in average precision" if project=="squad_gap" else "Increase in mean absolute error",
               project+"_permutation")
    ridge=pd.read_csv(HERE/"transfer_fit_ridge_terms.csv")
    matrix=ridge.pivot(index="term",columns="scheme",values="effect")
    order=matrix.abs().max(axis=1).nlargest(9).sort_values().index
    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    y=np.arange(len(order))
    for scheme,label,color,jitter in (("I1","Uniform",TEAL,-.12),("I2","Balanced",ORANGE,.12)):
        ax.scatter(matrix.loc[order,scheme],y+jitter,color=color,label=label)
    ax.set(yticks=y,yticklabels=[s.replace("_"," ") for s in order],xlabel="Rating points per training design-column standard deviation")
    ax.axvline(0,color=GRAY)
    ax.legend(frameon=False,fontsize=8)
    save(fig,"transfer_fit_ridge")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("base", "attribution"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.kind == "base":
        cohorts()
        squad_positions()
        squad_specs()
        transfer_rejections()
        weakness_specs()
        heatmaps()
    else:
        attributions()
