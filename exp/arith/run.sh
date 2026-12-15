#!/bin/sh
# Reproduces the addition experiment: data, three training runs on the GPU, evaluation, report.
#   exp/arith/run.sh WORK_DIR      (WORK_DIR gets the data and models; results/ and the report here)
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$HERE/../..; W=${1:-$HOME/arith}
mkdir -p "$W" && cd "$W"
python3 "$HERE/make_data.py" .
for f in train test; do awk -F= '{n=split($2,c,""); r=""; for(i=n;i>=1;i--) r=r c[i]; print $1"="r}' $f.txt > $f-rev.txt; done
(cd "$ROOT" && cargo build -q --release -p rust-cuda --bin rustgpt-gpu) && (cd "$HERE/eval" && cargo build -q --release)
G=$ROOT/target/release/rustgpt-gpu; E=$HERE/eval/target/release/arith-eval
C="--arch llama --tokenizer char --layers 4 --embd 256 --heads 4 --block 64 --dropout 0 --batch 64 --lr 1e-3 --min-lr 1e-4 --warmup 200 --log 250 --save-interval 0 --seed 1"
$G train --data train.txt $C --steps 4000 --eval-interval 250 --out model-plain > train-plain.log 2>&1
$G train --data train-rev.txt $C --steps 4000 --eval-interval 250 --out model-rev > train-rev.log 2>&1
$G train --data train.txt $C --steps 16000 --eval-interval 1000 --out model-plain16k > train-plain16k.log 2>&1
$E model-plain test.txt 64 > eval-plain.txt
head -2000 train.txt > train-sample.txt && $E model-plain train-sample.txt 64 > eval-plain-train.txt
$E model-plain16k test.txt 64 > eval-plain16k.txt
$E model-rev test-rev.txt 64 reversed > eval-rev.txt
for v in plain:4000:train.txt:test.txt: plain16k:16000:train.txt:test.txt: rev:4000:train-rev.txt:test-rev.txt:reversed; do
  IFS=: read k n data test rev <<X
$v
X
  $G train --data $data $C --precision f32 --steps $n --eval-interval $([ $n = 16000 ] && echo 1000 || echo 250) --out model-$k-f32 > train-$k-f32.log 2>&1
  $E model-$k-f32 $test 64 $rev > eval-$k-f32.txt
done
cp train-*.log eval-*.txt "$HERE/results/"
python3 "$HERE/gen_report.py"
