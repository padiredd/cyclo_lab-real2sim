#!/bin/bash
# Shared client for /kit/check and /kit/submit_trial: hands the program to the host and waits for the answer.
kind=$1; prog=$2
if [ -z "$prog" ] || [ ! -f "$prog" ]; then echo "usage: /kit/$kind /work/program.py"; exit 2; fi
id=$(date +%s%N)
req=/work/.requests/$id
mkdir -p "$req" && cp "$prog" "$req/program.py" && echo "$kind" > "$req/kind" && touch "$req/ready"
limit=$([ "$kind" = check ] && echo 120 || echo 900)
for ((t = 0; t < limit; t++)); do
  if [ -f "$req/reply.txt" ]; then cat "$req/reply.txt"; exit "$(cat "$req/exit" 2>/dev/null || echo 0)"; fi
  sleep 1
done
echo "No answer after ${limit} s (the request is still queued; run the command again later to see it counted)."; exit 1
