"""Render compensation and historical prediction summaries."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from salary_analysis import EXPERIENCE


def render(report,output):
    plt.rcParams.update({"figure.facecolor":"#faf8f5","axes.facecolor":"#faf8f5",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "font.size":11,"text.color":"#253142","axes.labelcolor":"#253142"})
    fig,ax=plt.subplots(figsize=(8.5,4.8),layout="constrained")
    years=report["years"]
    x=np.arange(len(years)); med=np.array([v["median"] for v in years])
    ax.errorbar(x,med,yerr=[med-[v["q25"] for v in years],[v["q75"] for v in years]-med],
                fmt="o",color="#344e70",capsize=5,markersize=7)
    ax.set_xticks(x,[f'{v["work_year"]}\nn={v["n"]:,}' for v in years])
    ax.set_ylabel("Reported annual salary (USD)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("\u0024{x:,.0f}"))
    ax.set_title("Median salary and middle 50% of reports",loc="left")
    ax.grid(axis="y",alpha=.18)
    fig.savefig(output/"salary_by_year.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,5),layout="constrained")
    rows=sorted(report["jobs"],key=lambda v:v["n"],reverse=True)[:10]
    rows=sorted(rows,key=lambda v:v["median"])
    med=np.array([v["median"] for v in rows]);y=np.arange(len(rows))
    ax.errorbar(med,y,xerr=[med-[v["q25"] for v in rows],[v["q75"] for v in rows]-med],
                fmt="o",color="#344e70",capsize=4)
    ax.set_yticks(y,[f'{v["job_title"]} ({v["n"]})' for v in rows])
    ax.xaxis.set_major_formatter(StrMethodFormatter("\u0024{x:,.0f}"))
    ax.set_xlabel("Reported annual salary (USD)")
    ax.set_title("Median and middle 50% for the ten most reported roles",loc="left")
    ax.grid(axis="x",alpha=.18)
    fig.savefig(output/"salary_by_role.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.3),layout="constrained")
    names=["median","group_median","ridge","random_forest"]; labels=["Historical median","Group median","Ridge regression","Random forest"]
    bars=ax.barh(labels,[report["prediction"]["test"][n]["mae"] for n in names],
                 color=["#344e70" if n==report["prediction"]["selected"] else "#b4bac3" for n in names])
    ax.invert_yaxis();ax.bar_label(bars,labels=[f'\u0024{report["prediction"]["test"][n]["mae"]:,.0f}' for n in names],padding=5)
    ax.set_xlim(0,max(v["mae"] for v in report["prediction"]["test"].values())*1.22)
    ax.xaxis.set_major_formatter(StrMethodFormatter("\u0024{x:,.0f}"))
    ax.set_xlabel("Mean absolute error on 2023 reports")
    ax.set_title("Salary prediction on a later year",loc="left")
    fig.savefig(output/"prediction_error.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout="constrained")
    years=report["us_share_by_year"]
    bars=ax.bar([str(v["year"]) for v in years],[v["us_share"]*100 for v in years],
                color="#94734e",width=.55)
    ax.bar_label(bars,labels=[f'{v["us_share"]:.1%}' for v in years],padding=5)
    ax.set_ylim(0,110)
    ax.set_ylabel("Share of reports (%)")
    ax.set_title("Share of reports from US employers",loc="left")
    ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.savefig(output/"survey_composition.png",dpi=160);plt.close(fig)
