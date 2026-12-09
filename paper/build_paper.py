"""Fill annex tables from results/, count words, and render manuscript.md to HTML (then PDF with Chrome)."""
import re, subprocess, sys
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent
T = P.parent / "results" / "tables"
repo_url = sys.argv[1] if len(sys.argv) > 1 else "[REPO_URL]"
name = sys.argv[2] if len(sys.argv) > 2 else "[FULL NAME]"


def pct(x): return f"{x:.1%}"
def md(df): return df.to_markdown(index=False)


grid = pd.read_csv(T / "dev_selection_grid.csv")
a = grid.groupby(["features", "rule"])["Sharpe"].mean().unstack().round(2).reset_index()
a.columns = ["Feature set", "Rule: bear (mean Sharpe)", "Rule: sharpe (mean Sharpe)"]
prof = pd.read_csv(T / "regime_profile_k3.csv")
prof.columns = ["Regime", "vol_30", "mom_30", "dd_180", "vol_ratio", "Next-day return", "Share of days", "Avg exposure"]
prof["Regime"] = ["0 sideways", "1 bull", "2 storm"]
for c in ["vol_30", "mom_30", "dd_180", "Next-day return", "Share of days"]:
    prof[c] = prof[c].map(lambda x: f"{x:.1%}")
prof[["vol_ratio", "Avg exposure"]] = prof[["vol_ratio", "Avg exposure"]].round(2)
sens = pd.read_csv(T / "sensitivity.csv")
sens = sens.pivot(index="model", columns="period", values=["Sharpe", "Max drawdown"])
sens.columns = [f"{m} ({p})" for m, p in sens.columns]
sens = sens.reset_index().rename(columns={"model": "Model"})
for c in sens.columns[1:]:
    sens[c] = sens[c].map(lambda x: f"{x:.1%}" if "drawdown" in c else f"{x:.2f}")
cal = pd.read_csv(T / "calendar_year_returns.csv").rename(columns={"Date": "Year"})
for c in cal.columns[1:]:
    cal[c] = cal[c].map(pct)
cost = pd.read_csv(T / "cost_sensitivity_test.csv")
cost = cost.pivot(index="cost_bps", columns="strategy", values="Sharpe").round(2).reset_index().rename(columns={"cost_bps": "Cost (bp)"})

sl = pd.read_csv(T / "stop_loss_grid.csv")
sl = sl.pivot_table(index=["stop", "re-entry"], columns="period", values=["Sharpe", "Max drawdown"]).reset_index()
sl.columns = ["Stop", "Re-entry", "Max DD (dev)", "Max DD (test)", "Sharpe (dev)", "Sharpe (test)"]
for c in ["Stop", "Re-entry", "Max DD (dev)", "Max DD (test)"]:
    sl[c] = sl[c].map(lambda x: f"{x:.0%}" if c in ("Stop", "Re-entry") else f"{x:.1%}")
for c in ["Sharpe (dev)", "Sharpe (test)"]:
    sl[c] = sl[c].map(lambda x: f"{x:.2f}")

s = (P / "manuscript.md").read_text()
s = s.replace("ANNEX_D", md(sl))
s = s.replace("ANNEX_A", md(a)).replace("ANNEX_B1", md(prof)).replace("ANNEX_B2", md(sens))
s = s.replace("ANNEX_C1", md(cal) + "\n\n*Calendar-year returns, net of 10 bp costs (2017-2019 development, 2026 to 15 November).*")
s = s.replace("ANNEX_C2", "Sharpe ratio by cost level:\n\n" + md(cost))

# word count: sections 1-4 only (excludes cover, abstract, tables, figures, captions, GenAI note, references, annexes)
body = s.split("## 1. Introduction")[1].split("## Use of Generative AI")[0]
body = "\n".join(l for l in body.splitlines()
                 if not l.startswith("|") and not l.startswith("![") and not l.startswith("*Table") and not l.startswith("#"))
words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,%/-]*", body))
print("main-text words:", words)
s = s.replace("[WORDS]", f"{words:,}").replace("[REPO_URL]", f"<{repo_url}>" if repo_url.startswith("http") else repo_url).replace("[FULL NAME]", name)
s = re.sub(r"(?m)^\*([^*\n]+)\*$", lambda m: "::: caption\n" + m.group(1) + "\n:::", s)
(P / "manuscript_filled.md").write_text(s)
subprocess.run(["pandoc", "manuscript_filled.md", "-o", "manuscript.html", "--standalone", "--css", "style.css",
                "--embed-resources", "--metadata", "pagetitle=Capstone manuscript", "--resource-path", str(P)], cwd=P, check=True)
