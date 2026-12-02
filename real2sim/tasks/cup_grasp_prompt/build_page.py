"""Build the results page of the cup-grasp prompt test from the finished sessions in data_local/cup_prompt/.

  python3 real2sim/tasks/cup_grasp_prompt/build_page.py p1_plain p2_rim_pinch ...   (the order on the page)
Writes data_local/cup_prompt/_page/index.html and copies up to N_VIDEOS evaluation videos per session into _page/v/.
A session's one-line reading of "did it pick the cup the way the instruction said" is taken from host/verdict.txt if it
exists (first line: yes / partly / no; rest: the reason); it is written by whoever reviews the result, not computed.
"""
import html
import json
import os
import shutil
import sys

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ROOT = os.path.join(REPO, "data_local", "cup_prompt")
OUT = os.path.join(ROOT, "_page")
N_VIDEOS = 6
E = html.escape

CSS = """
/* layout: one reading column; a summary table first, then one block per instruction (what was asked, what the hand did, videos) */
:root {
  --bg: #f6f8fb; --surface: #ffffff; --fg: #16202c; --muted: #5a6878; --line: #d6dde6;
  --accent: #1463d8; --accent-soft: #e4eefc; --good: #17734a; --good-soft: #dff3e8; --bad: #b3261e; --bad-soft: #fbe4e2;
  --warn: #8a5a00; --warn-soft: #fbefd2; --code-bg: #eef2f7;
  --display: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
  --body: "Inter", "Segoe UI", system-ui, sans-serif;
  --mono: ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0f151c; --surface: #17202a; --fg: #e6ecf3; --muted: #9aa8b8; --line: #2a3644;
  --accent: #6aa6ff; --accent-soft: #1b2c44; --good: #5fd39a; --good-soft: #153426; --bad: #ff8a80; --bad-soft: #41201d;
  --warn: #f0c060; --warn-soft: #3a2e12; --code-bg: #111921; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0f151c; --surface: #17202a; --fg: #e6ecf3; --muted: #9aa8b8; --line: #2a3644;
  --accent: #6aa6ff; --accent-soft: #1b2c44; --good: #5fd39a; --good-soft: #153426; --bad: #ff8a80; --bad-soft: #41201d;
  --warn: #f0c060; --warn-soft: #3a2e12; --code-bg: #111921; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font-family: var(--body); font-size: 15px; line-height: 1.55; }
.wrap { max-width: 1040px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 28px; }
h1, h2, h3 { font-family: var(--display); text-wrap: balance; margin: 0; line-height: 1.2; }
h1 { font-size: 30px; } h2 { font-size: 21px; } h3 { font-size: 15px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); }
p { margin: 0; max-width: 68ch; }
.lede { color: var(--muted); }
.stack { display: flex; flex-direction: column; gap: 12px; }
.tablebox { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
tr:last-child td { border-bottom: 0; }
th { font-family: var(--display); font-weight: 600; color: var(--muted); font-size: 13px; white-space: nowrap; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.chip { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 13px; font-weight: 600; white-space: nowrap; }
.yes { background: var(--good-soft); color: var(--good); } .no { background: var(--bad-soft); color: var(--bad); }
.partly { background: var(--warn-soft); color: var(--warn); } .plain { background: var(--accent-soft); color: var(--accent); }
section.run { border-top: 2px solid var(--fg); padding-top: 18px; display: flex; flex-direction: column; gap: 16px; }
blockquote { margin: 0; padding: 12px 16px; background: var(--accent-soft); border-radius: 8px; font-family: var(--display);
  font-size: 19px; line-height: 1.35; }
.cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; }
.cols > div { min-width: 0; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 14px; margin: 0; font-size: 14px; }
dt { color: var(--muted); } dd { margin: 0; font-variant-numeric: tabular-nums; }
.notes { white-space: pre-wrap; font-size: 14px; background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
  padding: 12px 14px; overflow-wrap: anywhere; }
.videos { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
figure { margin: 0; display: flex; flex-direction: column; gap: 4px; min-width: 0; }
video { width: 100%; max-width: 100%; border-radius: 6px; background: #000; display: block; }
figcaption { font-size: 13px; color: var(--muted); }
details { border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }
summary { cursor: pointer; padding: 9px 14px; font-weight: 600; }
summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
pre { margin: 0; padding: 12px 14px; background: var(--code-bg); font-family: var(--mono); font-size: 12.5px; line-height: 1.5;
  overflow-x: auto; border-top: 1px solid var(--line); border-radius: 0 0 8px 8px; }
code { font-family: var(--mono); font-size: .92em; }
.foot { color: var(--muted); font-size: 13.5px; }
.note { background: var(--warn-soft); color: var(--fg); border-radius: 8px; padding: 12px 16px; max-width: none; }
.note strong { color: var(--warn); }
"""


def load(sid):
    s = os.path.join(ROOT, sid)
    host = os.path.join(s, "host")
    d = {"sid": sid, "session": json.load(open(os.path.join(host, "session.json")))}
    d["eval_dir"] = "eval_accurate" if os.path.exists(os.path.join(host, "eval_accurate", "results.json")) else "eval"
    ev = os.path.join(host, d["eval_dir"], "results.json")     # eval_accurate = re-run with the corrected contact settings
    d["eval"] = json.load(open(ev)) if os.path.exists(ev) else None
    d["program"] = open(os.path.join(host, "final_program.py")).read() if os.path.exists(os.path.join(host, "final_program.py")) else ""
    notes = os.path.join(s, "work", "notes.md")
    d["notes"] = open(notes).read().strip() if os.path.exists(notes) else "(the agent wrote no notes.md)"
    v = os.path.join(host, "verdict.txt")
    d["verdict"] = open(v).read().strip().split("\n", 1) if os.path.exists(v) else None
    d["trials"] = []
    tdir = os.path.join(host, "trials")
    for n in sorted(os.listdir(tdir), key=int) if os.path.isdir(tdir) else []:
        r = os.path.join(tdir, n, "results.json")
        if os.path.exists(r):
            sm = json.load(open(r))["summary"]
            d["trials"].append((sm["successes"], sm["n"], sm["grasp_labels"]))
    d["usage"] = {}
    tr = os.path.join(host, "transcript.jsonl")
    if os.path.exists(tr):
        for ln in open(tr):
            try:
                j = json.loads(ln)
            except ValueError:
                continue
            if j.get("type") == "result":
                d["usage"] = {"cost": j.get("total_cost_usd"), "turns": j.get("num_turns")}
    return d


def outcome(e):
    """What happened to the cup in one episode (also for results written before the runner had `knocked_over`)."""
    if e["grasp"] is None:
        return "the cup never left the table"
    if not e["success"] and e["max_cup_tilt_deg"] >= 60.0:
        return "cup knocked over"
    return e["grasp"]["label"]


def stats(ev):
    """Outcome counts over all episodes, and the grasp medians over the episodes where the cup was actually held."""
    eps = ev["episodes"]
    labels = {}
    for e in eps:
        labels[outcome(e)] = labels.get(outcome(e), 0) + 1
    held = [e for e in eps if e["grasp"] is not None and outcome(e) != "cup knocked over"]

    def med(key):
        v = sorted(e["grasp"][key] for e in held)
        return round(v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]), 1) if v else None
    return labels, len(held), {k: med(k) for k in ("from_above_deg", "height_cm", "off_axis_cm", "finger_q")}


def pick_videos(d):
    """The first N_VIDEOS picked episodes (user 2026-11-15: no failure videos on the page; the counts stay in the text)."""
    return [e for e in d["eval"]["episodes"] if e["success"]][:N_VIDEOS]


def chip(verdict):
    if verdict is None:
        return '<span class="chip plain">not reviewed</span>'
    word = verdict[0].strip().lower()
    cls = word if word in ("yes", "no", "partly") else "plain"
    return f'<span class="chip {cls}">{E(verdict[0].strip())}</span>'


def labels_text(labels):
    return "; ".join(f"{E(k)} ({v})" for k, v in sorted(labels.items(), key=lambda kv: -kv[1]))


def section(d):
    ses, ev = d["session"], d["eval"]
    out = [f'<section class="run" id="{E(d["sid"])}">', f'<h3>Instruction</h3><blockquote>{E(ses["instruction"])}</blockquote>']
    if ev is None:
        out.append("<p>No evaluation: the session left no program.</p></section>")
        return "\n".join(out)
    sm = ev["summary"]
    labels, n_held, g = stats(ev)
    why = E(d["verdict"][1].strip()) if d["verdict"] and len(d["verdict"]) > 1 else ""
    trials = ", ".join(f"{a}/{b}" for a, b, _ in d["trials"]) or "none"
    cost = f'${d["usage"]["cost"]:.2f} API-equivalent' if d["usage"].get("cost") else "n/a"
    out.append('<div class="cols"><div class="stack"><h3>What the hand did (16 new cup positions)</h3><dl>'
               f'<dt>Picked</dt><dd><strong>{sm["successes"]} of {sm["n"]}</strong> (cup held off the table in {n_held})</dd>'
               f'<dt>Picked as instructed?</dt><dd>{chip(d["verdict"])} {why}</dd>'
               f'<dt>What happened</dt><dd>{labels_text(labels)}</dd>'
               + (f'<dt>Hand direction</dt><dd>{g["from_above_deg"]} deg from straight down (0 = from above, 90 = from the side)</dd>'
                  f'<dt>Where on the cup</dt><dd>{g["height_cm"]} cm above the bottom (cup 15.9 cm), pad centre {g["off_axis_cm"]} cm from the cup axis</dd>'
                  + (f'<dt>Finger value</dt><dd>{g["finger_q"]} while holding (0.157 open, 1.10 shut)</dd>' if g["finger_q"] > 0.2 else "")
                  if n_held else
                  '<dt>Grasp</dt><dd>none to measure: the cup was never held</dd>')
               + (f'<dt>Fingers inside the cup wall</dt><dd>{sm["median_collision_in_wall_mm"]} mm median, {sm["max_collision_in_wall_mm"]} mm '
                  f'worst episode (visible mesh: {sm["max_visual_in_wall_mm"]} mm worst)</dd>' if "max_collision_in_wall_mm" in sm else
                  '<dt>Fingers inside the cup wall</dt><dd>not measured (recorded before the contact fix)</dd>') +
               f'<dt>Cup slid before lift</dt><dd>{sm["median_pushed_before_lift_cm"]} cm (median)</dd>'
               f'<dt>Largest cup tilt</dt><dd>{sm["median_max_tilt_deg"]} deg (median)</dd>'
               f'<dt>Episode length</dt><dd>{str(sm["median_seconds_success"]) + " s (median of the picked ones)" if sm["median_seconds_success"] else "n/a"}</dd>'
               '</dl></div>'
               '<div class="stack"><h3>The agent session</h3><dl>'
               f'<dt>Model</dt><dd>{E(ses["model"])}, effort {E(ses["effort"])}</dd>'
               f'<dt>Time</dt><dd>{ses["seconds"] / 60:.1f} min, {cost}</dd>'
               f'<dt>Sim trials (picked of 8)</dt><dd>{trials}</dd>'
               + ('<dt>Contact</dt><dd>The program was written before the contact fix; the results and videos here are '
                  'that same program run again with the corrected contact.</dd>' if d["eval_dir"] == "eval_accurate" else
                  '<dt>Contact</dt><dd>Written and evaluated with the corrected contact.</dd>') +
               f'</dl><h3>Its own notes</h3><div class="notes">{E(d["notes"])}</div></div></div>')
    out.append('<div class="videos">')
    for e in pick_videos(d):
        src = os.path.join(ROOT, d["sid"], "host", d["eval_dir"], f"video_seed{e['seed']}.mp4")
        name = f"{d['sid']}_{'acc_' if d['eval_dir'] == 'eval_accurate' else ''}seed{e['seed']}.mp4"
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, "v", name))
            g = outcome(e)
            st = '<span class="chip yes">picked</span>' if e["success"] else '<span class="chip no">failed</span>'
            out.append(f'<figure><video controls muted loop playsinline preload="metadata" src="v/{name}"></video>'
                       f'<figcaption>{st} cup at x {e["cup_xy"][0]:.2f}, y {e["cup_xy"][1]:.2f} m. {E(g)}.</figcaption></figure>')
    out.append("</div>")
    out.append(f'<details><summary>The program the agent wrote ({len(d["program"].splitlines())} lines)</summary>'
               f'<pre><code>{E(d["program"])}</code></pre></details>')
    out.append("</section>")
    return "\n".join(out)


def main(sids):
    os.makedirs(os.path.join(OUT, "v"), exist_ok=True)
    runs = [load(s) for s in sids]
    rows = []
    for d in runs:
        sm = d["eval"]["summary"] if d["eval"] else None
        rows.append(f'<tr><td><a href="#{E(d["sid"])}">{E(d["session"]["instruction"])}</a></td>'
                    + (f'<td class="num">{sm["successes"]} / {sm["n"]}</td><td>{labels_text(stats(d["eval"])[0])}</td>'
                       f'<td>{chip(d["verdict"])}</td><td class="num">{str(sm["median_seconds_success"]) + " s" if sm["median_seconds_success"] else "n/a"}</td>' if sm else
                       '<td colspan="4">no program</td>') + "</tr>")
    npth = os.path.join(ROOT, "_page_note.html")       # optional status note under the header
    note = open(npth).read() if os.path.exists(npth) else ""
    xp = os.path.join(ROOT, "_page_extra.html")      # optional hand-written section (e.g. a reach check)
    extra = open(xp).read() if os.path.exists(xp) else ""
    body = f"""<title>Cup Grasp Prompt Test</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header class="stack">
<h1>Does the wording of the instruction change how the cup is picked?</h1>
<p class="lede">Each row is one instruction. An isolated agent that sees only a small robot API, the scene facts and the
instruction writes the code-as-policy program, with 5 sim trials of 8 episodes. The finished program then runs on 16 new
cup positions. The grasp is measured from the hand and cup poses at the moment the cup leaves the table, so it does not
depend on what the program says about itself.</p>
</header>
{note}
<div class="tablebox"><table>
<thead><tr><th>Instruction</th><th>Picked</th><th>What happened (episodes)</th><th>As instructed?</th><th>Length</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
{''.join(section(d) for d in runs)}
{extra}
<p class="foot">Sim: FFW SG2, real table height, left arm, the 15.9 cm handover cup (35 g, rigid, 12 mm collider wall),
cup centre x 0.46 to 0.54 m, y 0.14 to 0.26 m. Picked = 1 s after the program returns the cup's bottom is at least 5 cm
above the table and the cup is at the hand. Contact: the gripper's force is limited to the real 6 N m and physics runs
at 240 Hz, which keeps the fingers out of the cup's wall (the worst episode is listed per instruction). One agent
session per instruction, so small differences between rows are
within session-to-session variance; the grasp type is the reliable part. Videos: picked episodes only; head camera on the left, an
overview camera on the right.</p>
</div>"""
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write(body)
    print(f"page: {OUT}/index.html, {len(os.listdir(os.path.join(OUT, 'v')))} videos")


if __name__ == "__main__":
    main(sys.argv[1:])
