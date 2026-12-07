"""Render output/pnl.html from output/pnl.json (run pnl_daily.py first)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = open(os.path.join(HERE, "output", "pnl.json")).read().replace("NaN", "null")
page = open(os.path.join(HERE, "pnl_template.html")).read().replace("__DATA__", data)
open(os.path.join(HERE, "output", "pnl.html"), "w").write(page)
print("wrote output/pnl.html", len(page))
