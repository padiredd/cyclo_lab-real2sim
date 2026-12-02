#!/bin/bash
# One cup-grasp prompt test (README.md): an isolated agent writes the code-as-policy program from YOUR instruction, then
# the program is run on 16 new cup positions with videos and the grasp it actually used is measured.
#
#   real2sim/tasks/cup_grasp_prompt/prompt_cup.sh <name> <gpu> "<instruction>" [model] [minutes] [trials]
#   real2sim/tasks/cup_grasp_prompt/prompt_cup.sh rim_pinch 5 "Pinch the rim of the cup from above and lift it."
#   the instruction can also be a file:  ... prompt_cup.sh my_test 5 @my_instruction.txt
#   CUP=thin ... prompt_cup.sh ...   uses the real-fit cup of the cup-basket replays (--thin_cup: 3 mm collider wall,
#                                    soft contact) instead of cup_handover.usda (12 mm wall); FACTS.md says which.
#
# The agent = headless Claude Code in a bare ubuntu:22.04 container (as drawer_close/run_session.sh): the claude binary
# (read-only), /kit (read-only: TASK.md with the instruction, API.md, FACTS.md, two scene images, check, submit_trial),
# /work (its folder) and an empty HOME: no repo, no memory, no web, no subagents. Auth: CLAUDE_CODE_OAUTH_TOKEN
# (`claude setup-token`) or ANTHROPIC_API_KEY, or the token file below; the login credentials file is never copied.
# Outputs in data_local/cup_prompt/<name>/:
#   kit/                 what the agent saw (TASK.md = template + the instruction)
#   work/                what the agent wrote (program.py, notes.md, trials/)
#   host/transcript.jsonl, broker.log, programs/ (every program checked or submitted), trials/ (full trial results),
#   host/final_program.py, session.json
#   host/eval/           results.json + video_seed<S>.mp4 on seeds 2001-2016 (the answer)
set -u
if [ $# -lt 3 ]; then sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
sid=$1; gpu=$2; instr=$3; model=${4:-claude-sonnet-5-5}; minutes=${5:-60}; trials=${6:-5}
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
TASK=$REPO/real2sim/tasks/cup_grasp_prompt
S=$REPO/data_local/cup_prompt/$sid
EVAL_SEEDS=2001-2016
CUP=${CUP:-default}; CUP_FLAGS=""; [ "$CUP" = thin ] && CUP_FLAGS="--thin_cup"
EFFORT=high
PROMPT="Read /kit/TASK.md and complete the task described there."
CLAUDE_BIN=$(readlink -f "$(command -v claude)")
if [ -e "$S" ]; then echo "session $sid already exists: $S"; exit 1; fi
for f in FACTS.md API.md scene_head.png scene_overview.png; do
  [ -f "$TASK/kit/$f" ] || { echo "kit file missing: $TASK/kit/$f"; exit 1; }; done
TOKEN_FILE=~/.config/drawer_agents/oauth_token      # one line, the `claude setup-token` token (chmod 600)
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then export CLAUDE_CODE_OAUTH_TOKEN=$(cat "$TOKEN_FILE"); fi
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "set CLAUDE_CODE_OAUTH_TOKEN (claude setup-token) or ANTHROPIC_API_KEY first"; exit 1; fi
mkdir -p "$S/kit" "$S/work" "$S/host" "$S/home"
if [ "${instr:0:1}" = "@" ]; then cp "${instr:1}" "$S/host/instruction.txt"; else printf '%s\n' "$instr" > "$S/host/instruction.txt"; fi
cp -p "$TASK/kit/API.md" "$TASK/kit/FACTS.md" "$TASK/kit/scene_head.png" "$TASK/kit/scene_overview.png" \
      "$TASK/kit/check" "$TASK/kit/submit_trial" "$TASK/kit/_client.sh" "$S/kit/"
python3 - "$TASK/kit/TASK.template.md" "$S/host/instruction.txt" "$S/kit/TASK.md" "$trials" "$minutes" <<'EOF'
import sys
tpl, instr, out, trials, minutes = sys.argv[1:6]
text = open(instr).read().strip()
quoted = "\n".join("> " + ln if ln.strip() else ">" for ln in text.splitlines())
t = open(tpl).read()
assert "> {{INSTRUCTION}}" in t
open(out, "w").write(t.replace("> {{INSTRUCTION}}", quoted).replace("{{TRIALS}}", trials).replace("{{MINUTES}}", minutes))
EOF
if [ "$CUP" = thin ]; then python3 - "$S/kit/FACTS.md" <<'EOF2'
import sys
p = sys.argv[1]; s = open(p).read()
old = "  - its wall is **12 mm thick** (it is drawn thinner); the inside is hollow above 5 cm from the bottom;"
new = ("  - its wall is **3 mm thick**; the inside is hollow above 5 cm from the bottom;\n"
       "  - it is slightly soft to the touch: the pads sink in a little where they press;")
assert old in s
open(p, "w").write(s.replace(old, new))
EOF2
fi
AUTH=(); [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && AUTH+=(-e CLAUDE_CODE_OAUTH_TOKEN); [ -n "${ANTHROPIC_API_KEY:-}" ] && AUTH+=(-e ANTHROPIC_API_KEY)
python3 "$TASK/broker.py" --session "$S" --gpu "$gpu" --max_trials "$trials" --sim_flags="$CUP_FLAGS" &
broker=$!
start=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
echo "[PROMPT] $sid: agent $model started $start (limit $minutes min, $trials trials, GPU $gpu)"
docker run --rm --name "cup_agent_$sid" -u "$(id -u):$(id -g)" \
  -v "$CLAUDE_BIN:/usr/local/bin/claude:ro" -v "$S/kit:/kit:ro" -v "$S/work:/work" -v "$S/home:/home/agent" \
  "${AUTH[@]}" -e HOME=/home/agent -e DISABLE_AUTOUPDATER=1 -e BASH_DEFAULT_TIMEOUT_MS=600000 -e BASH_MAX_TIMEOUT_MS=900000 \
  -w /work ubuntu:22.04 \
  timeout "$((minutes * 60))" claude -p "$PROMPT" --model "$model" --effort "$EFFORT" \
    --allowedTools "Read" "Write" "Edit" "Glob" "Grep" "Bash(/kit/check:*)" "Bash(/kit/submit_trial:*)" \
    --disallowedTools "WebFetch" "WebSearch" "Agent" "Task" "NotebookEdit" \
    --strict-mcp-config --output-format stream-json --verbose \
  > "$S/host/transcript.jsonl" 2> "$S/host/claude_stderr.txt"
rc=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ); secs=$(( $(date +%s) - t0 ))
touch "$S/host/stop"; wait $broker
sha=none
if [ -f "$S/work/program.py" ]; then cp "$S/work/program.py" "$S/host/final_program.py"; sha=$(sha256sum "$S/host/final_program.py" | cut -c1-12); fi
python3 - "$S/host/session.json" "$sid" "$model" "$EFFORT" "$gpu" "$minutes" "$trials" "$start" "$end" "$secs" "$rc" "$sha" \
          "$(basename "$CLAUDE_BIN")" "$S/host/instruction.txt" "$CUP" <<'EOF'
import json, sys
out, sid, model, effort, gpu, minutes, trials, start, end, secs, rc, sha, ver, instr, cup = sys.argv[1:16]
json.dump({"session": sid, "cup": cup, "model": model, "effort": effort, "gpu": int(gpu), "limit_min": int(minutes), "trials": int(trials),
           "instruction": open(instr).read().strip(), "start": start, "end": end, "seconds": int(secs), "exit_code": int(rc),
           "final_program_sha": sha, "claude_version": ver}, open(out, "w"), indent=1)
EOF
echo "[PROMPT] $sid: agent done, exit $rc, ${secs}s, final program sha $sha"
if [ "$sha" = none ]; then echo "[PROMPT] $sid: no /work/program.py, nothing to evaluate"; exit 1; fi
"$REPO/real2sim/run.sh" --gpu "$gpu" --timeout 2400 --name "cupgrasp_${sid}_eval" real2sim/tasks/cup_grasp_prompt/run_cupgrasp.py \
  --real_setup --free_joint3 --grip_effort 6 --physics_hz 240 --penetration $CUP_FLAGS --program "data_local/cup_prompt/$sid/host/final_program.py" --seeds "$EVAL_SEEDS" --num_envs 8 \
  --out "data_local/cup_prompt/$sid/host/eval" --video > /dev/null 2>&1
grep "\[CUPGRASP\] .* picked" "$REPO/data_local/logs/cupgrasp_${sid}_eval.log" || echo "[PROMPT] $sid: evaluation did not finish (data_local/logs/cupgrasp_${sid}_eval.log)"
echo "[PROMPT] $sid: done -> $S/host/eval"
