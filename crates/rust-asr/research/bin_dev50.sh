#!/data/data/com.termux/files/usr/bin/bash
# RESEARCH 3.14: greedy (beam 1) text of the binary on dev-50 with the .tzf copies of tzfpatch.py -> bin_dev50_VAR_beam1.tsv
#   bin_dev50.sh VAR...   (VAR 'check': the unpatched file, first 5 sentences, compared with the stored text)
set -eu
cd "$(dirname "$0")"; T=~/ext/tinyasr; C=~/ext/asr-cache; D=~/ext/fleurs-kk-dev/dev; W=$TMPDIR/dev50-s16; mkdir -p $W $C/tzf
cut -f1 $C/bin_dev50_beam1.tsv | while read -r f; do [ -s $W/$f ] || ffmpeg -nostdin -loglevel error -i $D/$f -ar 16000 -ac 1 -c:a pcm_s16le $W/$f; done
run() { cut -f1 $C/bin_dev50_beam1.tsv | head -$2 | while read -r f; do printf '%s\t%s\n' $f "$($T/target/release/examples/transcribe $1 $T/models/silero_vad.onnx kk $W/$f ${THREADS:-3} 1 2>/dev/null </dev/null)"; done; }
for v in "$@"; do
  if [ $v = check ]; then run $T/models/kk-ky.tzf 5 | cmp - <(head -5 $C/bin_dev50_beam1.tsv) && echo 'check: same text'; continue; fi
  o=$C/bin_dev50_${v}_beam1.tsv; [ -s $o ] && { echo "$v: exists"; continue; }
  python3 tzfpatch.py $v $C/tzf/$v.tzf; run $C/tzf/$v.tzf 50 > $o.tmp; mv $o.tmp $o; rm $C/tzf/$v.tzf; echo "$v: $(wc -l < $o) lines"
done
