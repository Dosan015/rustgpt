#!/usr/bin/env bash
# model.sh LABEL RULE [model_bench args]: model_bench with GPU sampling
label=$1; rule=$2; shift 2
S=/tmp/claude-1000/-home-nvidia-rustgpt/08d87a34-1ab5-50d9-aeb2-3bdfc7550eaf/scratchpad/clk
nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits -lms 50 > $S/m.$$ &
P=$!; sleep 0.5
out=$(RULE=$rule ~/rustgpt/target/release/examples/model_bench "$@" 2>&1 | grep 'forward + backward' | sed 's/ → .*//')
kill $P; wait $P 2>/dev/null
awk -F', ' -v l="$label $rule $out" '$2+0>150 {n++; c+=$1; p+=$2; if($3 ~ /4$/) cap++} END {printf "%s | busy %d, mean SM clock %.0f MHz, mean power %.0f W, power-capped samples %d%%\n", l, n, c/n, p/n, 100*cap/n}' $S/m.$$
rm -f $S/m.$$
