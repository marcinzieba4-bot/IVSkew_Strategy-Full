"""Publish the IV Skew pages to zembihf.xyz (S3 s3bucketmz/veerock-site/static + CloudFront).

Since 2026-12-16 the pages show IV Skew Reversal (rule C, site_rulec.py) at the same URLs and in the same
card slots as the earlier Long/Short IV Skew; rename() turns the old display names on the strategies page and
the home card into the new ones (and points the home card's React link at the signals page).

  python deploy_site.py --dry-run   # build patched files into output/site_patched/, upload nothing
  python deploy_site.py             # back up, upload, patch, invalidate

What it does (idempotent: a second run does not duplicate anything):
  1. uploads Strategies/LongShortIVSkew/index.html and .../signals/index.html (from site_ivskew.py)
  2. strategies/index.html: activates the existing "Long/Short IV Skew - Coming Soon" tab button and
     overview card, and registers _CONTENT["longshort-ivskew"] (iframe to the tear sheet), the same
     way the other strategies are wired; on later runs refreshes the card's CAGR / Sharpe / max DD
     and the tab's one-line description
  3. index.html (Strategy Desk): adds a fifth card linking to the signals article, in BOTH the
     server HTML and the React (RSC) payload so hydration keeps it; "Four" -> "Five" strategies
  4. data/strategy_desk.json: sets the "longshort-ivskew" signal line (other entries untouched)
  5. rename(): the display names, card subtitle, card tile and tab blurb of IV Skew Reversal
Every file it overwrites is first copied to veerock-site/backups/<UTC>-veerock-site-static-<path>.
Credentials: AWS_Key / AWS_Pass.
"""
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import boto3

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "output", "site")
BUCKET, ROOT, DIST = "s3bucketmz", "veerock-site/static/", "E15IJW4438D21G"
ID = "longshort-ivskew"
TEAR, SIGNALS = "/Strategies/LongShortIVSkew/", "/Strategies/LongShortIVSkew/signals/"
CARD_SUB = "US sector equities vs sector ETFs"
OLD_BLURB = "up to 18 long names across nine SPDR sectors, each paired with a short in its sector ETF."
NEW_BLURB = ("a new basket of up to 18 long names across nine SPDR sectors every week, each held six weeks "
             "and paired with a short in its sector ETF.")
NAME = "IV Skew Reversal"
PNL = os.path.join(HERE, "output", "pnl_rulec.json")
_LEAD = "Sector-neutral US equities driven by options-market skew: "
_BLURB_C = ("Long-only US large caps bought after sharp pullbacks that the options market fears most: a new basket of up "
            "to ten of the 100 largest S&amp;P 500 companies every week, each held six weeks.")
RENAMES = [("Long/Short IV Skew", NAME), (CARD_SUB, "US large caps, long only"),
           ('9 sectors</div><div class="text-vr-faint text-xs">Long stock / short sector ETF',
            'Top 100</div><div class="text-vr-faint text-xs">S&amp;P 500 names, long only'),
           (_LEAD + OLD_BLURB, _BLURB_C), (_LEAD + NEW_BLURB, _BLURB_C),
           ('\\"href\\":\\"/strategies/longshort-ivskew/\\"', '\\"href\\":\\"' + SIGNALS + '\\"')]


def rename(html):
    """Old display strings -> IV Skew Reversal (idempotent: nothing to replace on later runs)."""
    for a, b in RENAMES:
        html = html.replace(a, b)
    return html


def session():
    return boto3.session.Session(aws_access_key_id=os.environ["AWS_Key"], aws_secret_access_key=os.environ["AWS_Pass"])


def note_text():
    d = json.load(open(PNL))["stats"]["A"]
    return f"Backtest +{d['cagr'] * 100:.1f}% CAGR · {d['sharpe']:.2f} Sharpe · −{abs(d['maxdd']) * 100:.1f}% max DD"


# ---------------------------------------------------------------- strategies/index.html
def patch_strategies(html, stats):
    if f'data-strategy="{ID}"' in html:
        return html, False
    btn_old = ('<button class="px-3.5 py-1.5 rounded-full text-[13px] font-medium border transition-colors strat-btn '
               'whitespace-nowrap border-transparent text-vr-muted hover:border-vr-border hover:text-vr-text">Long/Short IV Skew</button>')
    assert html.count(btn_old) == 1, "IV Skew tab button not found"
    html = html.replace(btn_old, btn_old.replace('">Long/Short IV Skew',
                        f'" data-strategy="{ID}" onclick="loadStrategy(\'{ID}\',this)">Long/Short IV Skew'))
    card_old = re.search(r'<div class="rounded-2xl border border-vr-border bg-vr-card p-7 flex flex-col opacity-50">\s*'
                         r'<div class="font-serif text-2xl font-bold text-vr-text mb-1">Long/Short IV Skew</div>.*?Coming Soon</span>\s*</div>',
                         html, re.S)
    assert card_old, "IV Skew overview card not found"
    card_new = (f'<div class="card-hover cursor-pointer rounded-2xl border border-vr-gold bg-gradient-to-b from-vr-gold/8 to-vr-card p-7 flex flex-col" '
                f'onclick="loadStrategy(\'{ID}\',document.querySelector(\'[data-strategy={ID}]\'))"> '
                f'<div class="font-serif text-2xl font-bold text-vr-text mb-1">Long/Short IV Skew</div> '
                f'<div class="text-vr-faint text-xs uppercase tracking-wide mb-4">{CARD_SUB}</div> '
                f'<div class="grid grid-cols-2 gap-3 mb-5 flex-1"> '
                f'<div><div class="font-serif text-xl font-bold text-vr-gold">+{stats["cagr"] * 100:.1f}%</div><div class="text-vr-faint text-xs">CAGR (backtest)</div></div> '
                f'<div><div class="font-serif text-xl font-bold text-vr-gold">{stats["sharpe"]:.2f}</div><div class="text-vr-faint text-xs">Sharpe</div></div> '
                f'<div><div class="font-serif text-xl font-bold text-vr-text">&#8722;{abs(stats["maxdd"]) * 100:.1f}%</div><div class="text-vr-faint text-xs">Max Drawdown</div></div> '
                f'<div><div class="font-serif text-xl font-bold text-vr-text">9 sectors</div><div class="text-vr-faint text-xs">Long stock / short sector ETF</div></div> '
                f'</div> <span class="text-vr-gold text-xs font-semibold">View Strategy &#8594;</span> </div>')
    html = html[:card_old.start()] + card_new + html[card_old.end():]
    anchor = '_CONTENT["impliedvol-tradfi"] = \''
    i = html.find(anchor)
    assert i > 0, "TradFI content entry not found"
    j = html.find("';", i) + 2
    content = (f'\n// {datetime.now(timezone.utc).date()}: Long/Short IV Skew activated (tab button + overview card wired like\n'
               f'// impliedvol-tradfi). Tear sheet lives at {TEAR}index.html, current signals at {SIGNALS}.\n'
               f'_CONTENT["{ID}"] = \'<div class="mb-10"><div class="flex items-center gap-2 mb-4"><span class="w-6 h-px bg-vr-gold"></span>'
               '<span class="text-vr-gold text-xs font-semibold tracking-widest uppercase">TradFI Strategy</span></div>'
               '<h1 class="font-serif text-4xl md:text-5xl font-bold text-vr-text mb-4">Long/Short IV Skew</h1>'
               f'<p class="text-vr-muted text-lg max-w-2xl leading-relaxed">Sector-neutral US equities driven by options-market skew: {NEW_BLURB} '
               f'<a href="{SIGNALS}" class="text-vr-gold">Current signals &#8594;</a></p></div>'
               f'<iframe src="{TEAR}index.html" title="Long/Short IV Skew Tearsheet" style="width:100%;height:1400px;border:1px solid #e5e5ee;'
               'border-radius:12px;background:#ffffff" onload="try{var d=this.contentWindow.document;this.style.height=(d.documentElement.scrollHeight+32)+&#39;px&#39;}catch(e){}"></iframe>\';')
    html = html[:j] + content + html[j:]
    return html, True


def refresh_strategies(html, stats):
    """Keep the activated card's backtest figures and the tab blurb current (idempotent)."""
    before = html
    html = rename(html)
    k = html.find(f"onclick=\"loadStrategy('{ID}',document")
    assert k > 0, "IV Skew overview card not found"
    a = html.rfind('<div class="card-hover', 0, k)
    b = _match_div(html, a)
    sign = lambda x: ("+" if x >= 0 else "&#8722;") + f"{abs(x) * 100:.1f}%"  # noqa: E731
    card = html[a:b]
    for label, val in (("CAGR \\(backtest\\)", sign(stats["cagr"])), ("Sharpe", f"{stats['sharpe']:.2f}"),
                       ("Max Drawdown", sign(stats["maxdd"]))):
        card, n = re.subn(r'(font-bold text-vr-(?:gold|text)">)[^<]*(</div><div class="text-vr-faint text-xs">' + label + ')',
                          lambda m, v=val: m.group(1) + v + m.group(2), card)
        assert n == 1, f"card figure {label} not found"
    html = html[:a] + card + html[b:]
    return html, html != before


# ---------------------------------------------------------------- index.html (Strategy Desk)
def _match_div(html, start):
    depth, i = 0, start
    for m in re.finditer(r'<div\b|</div>', html[start:]):
        depth += 1 if m.group(0) == '<div' else -1
        if depth == 0:
            return start + m.end()
    raise ValueError("unbalanced div")


def _match_bracket(s, start):
    depth, in_str, i = 0, False, start
    while i < len(s):
        if s.startswith('\\"', i):
            in_str = not in_str
            i += 2
            continue
        c = s[i]
        if not in_str:
            if c == '[':
                depth += 1
            elif c == ']':
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError("unbalanced bracket")


def _retarget(card, note, rsc):
    q = '\\"' if rsc else '"'
    card = card.replace(f'href={q}/strategies/insidespx-momentum/{q}', f'href={q}{SIGNALS}{q}')
    card = card.replace("InsideSPX Momentum", "Long/Short IV Skew").replace("SPX top-100 options momentum", CARD_SUB)
    card = card.replace("insidespx-momentum", ID)
    if rsc:
        card = re.sub(r'(sd-pfnote-' + ID + r'\\",\\"children\\":\\")(.*?)(\\")', lambda m: m.group(1) + note + m.group(3), card)
    else:
        card = re.sub(r'(id="sd-pfnote-' + ID + r'">)(.*?)(</div>)', lambda m: m.group(1) + note + m.group(3), card)
    assert ID in card and note in card, "card retarget failed"
    return card


def _fmt(x):
    if round(abs(x) * 100, 1) == 0:
        return "0.0%"
    return ("+" if x >= 0 else "−") + f"{abs(x) * 100:.1f}%"


def _perf_block(card):
    """Bottom of the IV Skew card: the two labelled lines in desk_card.json (month and year to date).
    Keeps the sd-pfval/sd-pfdelta/sd-pfnote ids so strategy-desk.js still fills the signal line."""
    tone = lambda x: "text-vr-green" if round(x * 100, 1) >= 0 else "text-vr-red"  # noqa: E731
    (l1, v1), (l2, v2) = card["lines"]
    lines = [(f"sd-pfnote-{ID}", l1, f"sd-pfval-{ID}", v1, "mb-1"), (None, l2, f"sd-pfdelta-{ID}", v2, "")]
    html = '<div class="border-t border-vr-border pt-3 mt-auto">'
    rsc_children = []
    for lid, label, vid, val, mb in lines:
        lab_attr = f' id="{lid}"' if lid else ""
        cls_row = ("flex items-center justify-between " + mb).strip()
        html += (f'<div class="{cls_row}"><span class="text-vr-muted text-sm"{lab_attr}>{label}</span>'
                 f'<span class="font-serif text-2xl font-bold {tone(val)}" id="{vid}">{_fmt(val)}</span></div>')
        lab = {"className": "text-vr-muted text-sm", **({"id": lid} if lid else {}), "children": label}
        rsc_children.append(["$", "div", None, {"className": cls_row, "children": [
            ["$", "span", None, lab],
            ["$", "span", None, {"className": f"font-serif text-2xl font-bold {tone(val)}", "id": vid, "children": _fmt(val)}]]}])
    html += "</div>"
    el = ["$", "div", None, {"className": "border-t border-vr-border pt-3 mt-auto", "children": rsc_children}]
    rsc = json.dumps(json.dumps(el, separators=(",", ":"), ensure_ascii=False), ensure_ascii=False)[1:-1]
    return html, rsc


def set_card_perf(html, card):
    """Replace the bottom block of the IV Skew card, in the HTML and in the React payload."""
    blk_html, blk_rsc = _perf_block(card)
    k = html.find(f'id="sd-sigtext-{ID}"')
    a = html.find('<div class="border-t border-vr-border pt-3 mt-auto">', k)
    b = _match_div(html, a)
    html = html[:a] + blk_html + html[b:]
    k = html.find(f'sd-sigtext-{ID}\\"')
    a = html.find('[\\"$\\",\\"div\\",null,{\\"className\\":\\"border-t border-vr-border pt-3 mt-auto\\"', k)
    b = _match_bracket(html, a)
    return html[:a] + blk_rsc + html[b:]


def patch_home(html, note, card):
    before = html
    if f"sd-pfval-{ID}" not in html:
        html = _insert_card(html, note)
    html = set_card_perf(rename(html), card)
    assert html.count(f"sd-pfval-{ID}") == 2 and html.count(f"sd-sigtext-{ID}") == 2
    return html, html != before


def _insert_card(html, note):
    # server-rendered HTML
    k = html.find('id="sd-sigdot-insidespx-momentum"')
    a = html.rfind('<div class="rounded-2xl border border-vr-border bg-vr-card p-7 flex flex-col">', 0, k)
    b = _match_div(html, a)
    html = html[:b] + _retarget(html[a:b], note, rsc=False) + html[b:]
    # React payload
    k = html.find('sd-sigdot-insidespx-momentum\\"')
    a = html.rfind('[\\"$\\",\\"div\\",null,{\\"className\\":\\"rounded-2xl border border-vr-border bg-vr-card p-7 flex flex-col\\"', 0, k)
    b = _match_bracket(html, a)
    html = html[:b] + "," + _retarget(html[a:b], note, rsc=True) + html[b:]
    n = html.count("Four systematic strategies")
    assert n == 2, f"expected 2 'Four systematic strategies', found {n}"
    html = html.replace("Four systematic strategies", "Five systematic strategies")
    assert html.count(f"sd-pfval-{ID}") == 2
    return html


def main():
    dry = "--dry-run" in sys.argv
    s3 = session().client("s3")
    get = lambda k: s3.get_object(Bucket=BUCKET, Key=ROOT + k)["Body"].read().decode("utf-8")  # noqa: E731
    stats = json.load(open(PNL))["stats"]["A"]
    note = note_text()
    changes = {}
    for k in ("Strategies/LongShortIVSkew/index.html", "Strategies/LongShortIVSkew/signals/index.html"):
        changes[k] = (open(os.path.join(SITE, k)).read(), "text/html")
    st, ch = patch_strategies(get("strategies/index.html"), stats)
    st, ch2 = refresh_strategies(st, stats)
    if ch or ch2:
        changes["strategies/index.html"] = (st, "text/html")
    card = json.load(open(os.path.join(SITE, "desk_card.json")))
    home, ch = patch_home(get("index.html"), note, card)
    if ch:
        changes["index.html"] = (home, "text/html")
    feed = json.loads(get("data/strategy_desk.json"))
    feed["strategies"][ID] = json.load(open(os.path.join(SITE, "desk_entry.json")))
    feed["generated_at"] = datetime.now(timezone.utc).isoformat()
    changes["data/strategy_desk.json"] = (json.dumps(feed, indent=1), "application/json")

    if dry:
        out = os.path.join(HERE, "output", "site_patched")
        for k, (body, _) in changes.items():
            p = os.path.join(out, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(body)
        print("dry run: wrote", list(changes), "to", out)
        return
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k, (body, ctype) in changes.items():
        try:
            s3.copy_object(Bucket=BUCKET, CopySource={"Bucket": BUCKET, "Key": ROOT + k},
                           Key=f"veerock-site/backups/{ts}-veerock-site-static-{k.replace('/', '-')}")
            print("backed up", k)
        except s3.exceptions.ClientError:
            print("new file", k)
        s3.put_object(Bucket=BUCKET, Key=ROOT + k, Body=body.encode("utf-8"), ContentType=ctype,
                      CacheControl="public, max-age=60, must-revalidate")
        print("uploaded", k)
    cf = session().client("cloudfront")
    paths = ["/", "/index.html", "/strategies/*", "/Strategies/LongShortIVSkew/*", "/data/strategy_desk.json"]
    inv = cf.create_invalidation(DistributionId=DIST, InvalidationBatch={
        "Paths": {"Quantity": len(paths), "Items": paths}, "CallerReference": f"ivskew-{ts}-{time.time()}"})
    print("invalidation", inv["Invalidation"]["Id"], "| backups prefix", f"veerock-site/backups/{ts}-")


if __name__ == "__main__":
    main()
