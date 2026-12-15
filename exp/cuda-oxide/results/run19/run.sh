#!/usr/bin/env bash
# run.sh LABEL VARIANTS SHAPES... : runs tile_probe with GPU sampling; prints results + clock/power summary
label=$1; variants=$2; shift 2
S=/tmp/claude-1000/-home-nvidia-rustgpt/08d87a34-1ab5-50d9-aeb2-3bdfc7550eaf/scratchpad/clk
cap() { nvidia-smi -q -d PERFORMANCE | awk -F: '/SW Power Capping/{gsub(/[^0-9]/,"",$2); print $2}'; }
c0=$(cap)
nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits -lms 50 > $S/smi.$$ &
P=$!
sleep 0.5
out=$(VARIANTS=$variants ~/rustgpt/target/release/examples/tile_probe "$@")
kill $P; wait $P 2>/dev/null
c1=$(cap)
echo "$out" | sed "s/^/[$label] /"
awk -F', ' '$2+0>150 {n++; clk[n]=$1; p+=$2; if($2>pm)pm=$2; if($3!="0x0000000000000000" && $3!="0x0000000000000001") r[$3]++} END {asort(clk); printf "  busy samples %d, SM clock median %d MHz (min %d max %d), mean power %.0f W max %.0f W, reasons:", n, clk[int((n+1)/2)], clk[1], clk[n], p/n, pm; for (k in r) printf " %s×%d", k, r[k]; print ""}' $S/smi.$$
echo "  SW power capping during run: $(( (c1 - c0) / 1000 )) ms"
rm -f $S/smi.$$
