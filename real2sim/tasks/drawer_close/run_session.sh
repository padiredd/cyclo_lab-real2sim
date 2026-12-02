#!/bin/bash
# One isolated agent session for the drawer-close model comparison (README.md). HIDDEN from the agents.
#   real2sim/tasks/drawer_close/run_session.sh <session_id> <model id> <gpu> [minutes=90]
# e.g. run_session.sh opus_1 claude-opus-5-5 4
#
# The agent = headless Claude Code in a bare ubuntu:22.04 container: the claude binary (read-only), /kit (read-only),
# /work (this session's folder), and an empty HOME (no memory, no settings, no repo). Auth: CLAUDE_CODE_OAUTH_TOKEN
# (from `claude setup-token`) or ANTHROPIC_API_KEY in the environment, passed through; the login credentials file is
# NOT copied (a refresh inside the container could rotate the token and sign the main session out). Tools: Read/Write/Edit/Glob/Grep and Bash limited to /kit/check and /kit/submit_trial; no web, no subagents,
# no MCP. Same prompt, effort, limits for every session. The broker (broker.py) runs next to it on the host.
# Outputs in data_local/drawer_sessions/<sid>/: work/ (what the agent wrote), host/transcript.jsonl (stream-json),
# host/broker.log, host/programs/ (every program checked or submitted), host/final_program.py (+ sha), host/session.json.
set -u
sid=$1; model=$2; gpu=$3; minutes=${4:-90}
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
KIT=$REPO/real2sim/tasks/drawer_close/kit
S=$REPO/data_local/drawer_sessions/$sid
CLAUDE_BIN=$(readlink -f "$(command -v claude)")
PROMPT="Read /kit/TASK.md and complete the task described there."
EFFORT=high
if [ -e "$S" ]; then echo "session $sid already exists: $S"; exit 1; fi
TOKEN_FILE=~/.config/drawer_agents/oauth_token      # optional: one line, the `claude setup-token` token (chmod 600)
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then export CLAUDE_CODE_OAUTH_TOKEN=$(cat "$TOKEN_FILE"); fi
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "set CLAUDE_CODE_OAUTH_TOKEN (claude setup-token) or ANTHROPIC_API_KEY first"; exit 1; fi
mkdir -p "$S/work" "$S/host" "$S/home"
AUTH=(); [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && AUTH+=(-e CLAUDE_CODE_OAUTH_TOKEN); [ -n "${ANTHROPIC_API_KEY:-}" ] && AUTH+=(-e ANTHROPIC_API_KEY)
python3 "$REPO/real2sim/tasks/drawer_close/broker.py" --session "$S" --gpu "$gpu" &
broker=$!
start=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
docker run --rm --name "drawer_agent_$sid" -u "$(id -u):$(id -g)" \
  -v "$CLAUDE_BIN:/usr/local/bin/claude:ro" -v "$KIT:/kit:ro" -v "$S/work:/work" -v "$S/home:/home/agent" \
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
cat > "$S/host/session.json" <<EOF
{"session": "$sid", "model": "$model", "effort": "$EFFORT", "gpu": $gpu, "limit_min": $minutes, "prompt": "$PROMPT",
 "start": "$start", "end": "$end", "seconds": $secs, "exit_code": $rc, "final_program_sha": "$sha",
 "claude_version": "$(basename "$CLAUDE_BIN")"}
EOF
echo "[SESSION] $sid done: exit $rc, ${secs}s, final program sha $sha"
