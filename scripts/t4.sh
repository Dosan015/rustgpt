#!/usr/bin/env bash
# t4.sh — Claude Code (немесе өзіңіз) Fedora-дан Colab T4-ті басқаратын скрипт.
# Көмек: ./t4.sh help
set -uo pipefail
# Бүкіл скрипт { } ішінде: bash оны орындамас бұрын толық оқиды, сондықтан жүріп тұрған
# watch/bg кезінде файлды өзгерту оларды бұзбайды.
{
export PATH="$PATH:$HOME/.local/bin"

S="${T4_SESSION:-t4}"
GPU="${T4_GPU:-T4}"
LOCAL="${T4_LOCAL:-$HOME/colab-runs}"   # нәтиже түсетін бума (ноутбукте)
SYNC_SEC="${T4_SYNC_SEC:-600}"

say() { echo "[t4] $*"; }
die() { echo "[t4] ҚАТЕ: $*" >&2; exit 1; }

# Қашықтағы ортаның айнымалылары. SSH ортасында CUDA жолдары болмауы мүмкін.
PRE="export PATH=\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"
PRE+=" LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib64-nvidia CUDA_HOME=/usr/local/cuda"
PRE+=" SRC=/content/src RUNS=/content/runs"

# Colab бір runtime-қа бір уақытта бір ғана `colab ssh` береді (екіншісі: HTTP 429), сондықтан
# осы ноутбуктегі барлық ssh (watch, pull, rsync, run) бір құлыппен кезекке тұрады.
mkdir -p "$LOCAL"; LOCK="$LOCAL/.ssh.lock"
# Кезекпен жүрсе де сервер алдыңғы ssh-ты кейде кеш босатады (429). 429 кезінде қосылыс
# мүлде ашылмайды, сондықтан күтіп қайталау қауіпсіз. cssh ФАЙЛ АРГ...: stdin ФАЙЛ-дан.
cssh() {
  local in="$1" err rc i; shift; err=$(mktemp)
  for i in 1 2 3 4 5 6; do
    flock "$LOCK" colab ssh -s "$S" -- "$@" <"$in" 2> >(tee "$err" >&2); rc=$?
    sleep 0.3
    grep -q 'HTTP 429' "$err" || break
    echo "[t4] ssh бос емес (429), $((i*5)) с күтіп қайталаймын" >&2; sleep $((i*5))
  done
  rm -f "$err"; return $rc
}
# Бір команда жолы (stdin жабық)
rsh() { cssh /dev/null "$PRE; $1"; }
# stdin-нен көп жолды скрипт, аргументтерімен
rscript() { local f rc; f=$(mktemp); { echo "$PRE"; cat; } >"$f"; cssh "$f" bash -s -- "$@"; rc=$?; rm -f "$f"; return $rc; }

have_session() { colab sessions 2>/dev/null </dev/null | grep -qF "[$S] "; }
need_session() { have_session || die "'$S' сессиясы жоқ. Алдымен: $0 up"; }
check_name() { [[ "${1:-}" =~ ^[A-Za-z0-9_.-]+$ && "$1" != .* ]] || die "run атауы керек (әріп, сан, _ . -)"; }

ME=$(realpath "$0")

# rsync Colab-пен colab ssh арқылы сөйлеседі: rsync бұл скриптті "ssh" орнына шақырады
rs() { T4_SESSION="$S" rsync -e "bash $(printf %q "$ME") _rsh" "$@"; }
need_rsync() {
  command -v rsync >/dev/null || die "ноутбукте rsync жоқ: sudo dnf install -y rsync"
  rsh 'command -v rsync >/dev/null || { apt-get update -qq; apt-get install -y -qq rsync; } >/dev/null 2>&1; command -v rsync >/dev/null' ||
    die "Colab-та rsync орнатылмады"
}

# pull_run АТАУ [all]: әдепкіде дәл қазір жазылып жатқан файлды өткізіп жібереді
pull_run() {
  local n="$1" cond="\\( -name log -o ! -newermt '-20 seconds' \\)"
  [ "${2:-}" = all ] && cond=""
  mkdir -p "$LOCAL/$n"
  (
    flock 9
    set -o pipefail
    # Тізім алдымен файлға: rsh пен rsync-тің ssh-ы қатар ашылмауы керек (бір ssh ережесі)
    local list; list=$(mktemp)
    rsh "cd \$RUNS/$n && find . -type f ! -name pid ! -name runner.sh ! -name STOP $cond -printf '%P\\0'" >"$list" &&
      { for i in 1 2 3 4; do  # rsync-тің ssh-ы да 429 алуы мүмкін: rsync қайталауға қауіпсіз
          rs -rt --from0 --files-from="$list" "colab:/content/runs/$n/" "$LOCAL/$n/" && break
          [ $i = 4 ] && false; sleep $((i*5))
        done; }
    local rc=$?; rm -f "$list"; exit $rc
  ) 9>"$LOCAL/.$n.lock"
}

cmd_pull() {
  check_name "${1:-}"; need_session; need_rsync
  pull_run "$1" || die "толық көшпеді, қайталаңыз"
  say "көшті: $LOCAL/$1"; ls -lh "$LOCAL/$1/out"
}

# bg өзі іске қосады: оқыту біткенше ноутбукке көшіріп отырады
cmd_watch() {
  check_name "${1:-}"
  local n="$1" t=0 st
  exec 8>"$LOCAL/.$n.watch"; flock -n 8 || { say "'$n' бақылауда"; return 0; }
  while sleep 20; do
    t=$((t+20))
    [ $t -ge "$SYNC_SEC" ] || [ "${T4_FAST:-0}" = 1 ] || continue
    t=0
    if st=$(rsh "if [ -f \$RUNS/$n/exit ]; then echo done; else echo live; fi"); then
      if [ "$st" = done ]; then
        pull_run "$n" all && { echo "$(date +%T) бітті, бәрі көшті"; return 0; }
      else pull_run "$n" && echo "$(date +%T) көшті"; fi
    elif st=$(colab sessions 2>/dev/null </dev/null) && ! grep -qF "[$S] " <<<"$st"; then
      echo "$(date +%T) сессия жабылған, бақылау тоқтады"; return 1
    else echo "$(date +%T) байланыс жоқ, кейін қайталаймын"; fi
  done
}

cmd_up() {
  command -v colab >/dev/null || die "colab табылмады: python3 -m pip install --user google-colab-cli"
  [ -f ~/.ssh/id_ed25519.pub ] || [ -f ~/.ssh/id_ecdsa.pub ] || die "SSH кілті жоқ: ssh-keygen -t ed25519"
  if have_session; then
    say "'$S' сессиясы ашық тұр, соны қолданамыз"
  else
    colab new -s "$S" --gpu "$GPU" </dev/null || {
      echo; colab sessions </dev/null
      die "GPU берілмеді. Тізімде бөтен [?] сессия болса, оны жабуды адам шешеді."
    }
  fi
  cmd_status
}

cmd_push() {
  need_session
  local root tmp rev
  root=$(git rev-parse --show-toplevel 2>/dev/null) || die "git репосының ішінен іске қосыңыз"
  [ -f "$root/Cargo.toml" ] || die "$root ішінде Cargo.toml жоқ"
  tmp=$(mktemp -d); trap "rm -rf $(printf %q "$tmp")" EXIT
  rev="$(git -C "$root" log --oneline -1 2>/dev/null) | commit-сіз: $(git -C "$root" status --porcelain | wc -l)"
  # Бақылаудағы және жаңа файлдар; .gitignore ішіндегілер кірмейді
  (cd "$root" && git ls-files -co --exclude-standard -z |
    while IFS= read -r -d '' f; do
      if [ -f "$f" ] || [ -L "$f" ]; then printf '%s\0' "$f"; fi
    done | tar --null --no-recursion -T - -czf "$tmp/src.tar.gz") || die "архив жасалмады"
  local mb=$(( $(stat -c %s "$tmp/src.tar.gz") / 1048576 ))
  [ "$mb" -le 100 ] || die "архив ${mb} МБ. Үлкен файлдарды .gitignore-ға қосыңыз"
  colab upload -s "$S" "$tmp/src.tar.gz" /content/t4-src.tar.gz </dev/null || die "жүктелмеді"
  apply_archive /content/t4-src.tar.gz "$rev"
}


# Мазмұны өзгерген файлды ғана жазады: cargo дұрыс әрі аз жинайды.
# Тек алдыңғы push әкелген файлдар өшіріледі, оқыту нәтижесіне тимейді.
apply_archive() {
  rscript "$1" "$2" <<'EOF'
set -euo pipefail
ST=/content/.t4-stage; MF=/content/.t4-manifest
[ -f "$1" ] || { echo "архив жоқ: $1"; exit 1; }
rm -rf $ST; mkdir -p $ST "$SRC"
tar xzf "$1" -C $ST --no-same-owner
cd $ST
[ -f Cargo.toml ] || { echo "архивте Cargo.toml жоқ"; exit 1; }
find . -path ./target -prune -o \( -type f -o -type l \) -print0 | sort -z > $MF.new
n=0; d=0
while IFS= read -r -d '' f; do
  if ! cmp -s "$f" "$SRC/$f"; then
    mkdir -p "$SRC/$(dirname "$f")"
    cp -P --remove-destination "$f" "$SRC/$f"; n=$((n+1))
  fi
done < $MF.new
if [ -f $MF ]; then
  while IFS= read -r -d '' f; do rm -f "$SRC/$f"; d=$((d+1)); done < <(comm -z -23 $MF $MF.new)
fi
mv $MF.new $MF; rm -rf $ST
echo "$2" > /content/.t4-rev
echo "[t4] жаңарды: $n, өшірілді: $d файл"; cat /content/.t4-rev
EOF
}

cmd_build() {
  need_session
  rscript "$@" <<'EOF'
set -euo pipefail
[ -f "$SRC/Cargo.toml" ] || { echo "код жоқ, алдымен push"; exit 1; }
if ! command -v cargo >/dev/null; then
  curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh; sh /tmp/rustup.sh -y -q </dev/null
fi
cd "$SRC"
cargo build --release "$@" </dev/null
echo "[t4] BUILD OK"
find target/release -maxdepth 1 -type f -executable -printf '  %f\n'
EOF
}

cmd_run() {
  need_session
  [ $# -gt 0 ] || die "команда беріңіз: $0 run 'cargo test --release'"
  rsh "cd \$SRC || exit 1; $*"
}

# Тесттер 10 минуттан асады: фонда, логтары $OUT/logs ішінде (ноутбукте ~/colab-runs/АТАУ/out/logs)
cmd_test() {
  cmd_bg "${1:-test}" 'LOG_DIR=$OUT/logs RUST_CUDA_REQUIRED=1 bash scripts/colab_t4.sh'
}

cmd_bg() {
  local name="${1:-}"; check_name "$name"; shift
  [ $# -gt 0 ] || die "команда беріңіз: $0 bg $name 'команда --out \$OUT'"
  need_session; need_rsync
  # Жаңа VM болса, алдыңғы нәтижені ноутбуктен қайтарады
  if [ -d "$LOCAL/$name/out" ] && ! rsh "test -d \$RUNS/$name"; then
    say "ноутбуктен қалпына келтіріліп жатыр: $LOCAL/$name"
    rsh "rm -rf \$RUNS/$name.part; mkdir -p \$RUNS/$name.part" &&
      rs -rt --exclude=/watch.log --exclude=/exit "$LOCAL/$name/" "colab:/content/runs/$name.part/" &&
      rsh "mv \$RUNS/$name.part \$RUNS/$name" || die "қалпына келмеді, оқыту басталған жоқ"
  fi
  rscript "$name" "$*" <<'EOF' || exit 1
set -euo pipefail
N="$1"; R="$RUNS/$N"
for p in "$RUNS"/*/pid; do
  [ -f "$p" ] || continue
  if kill -0 "$(cat "$p")" 2>/dev/null; then echo "[t4] басқа run жүріп тұр: $p"; exit 1; fi
done
mkdir -p "$R/out"
rm -f "$R/exit" "$R/pid"; find "$R/out" -name STOP -type f -delete
printf '%s\n' "$2" > "$R/cmd"
cat > "$R/runner.sh" <<'RUN'
#!/usr/bin/env bash
R="$1"; export OUT="$R/out"
( cd "$SRC" && exec bash "$R/cmd" ) >> "$R/log" 2>&1 </dev/null
code=$?
echo "=== аяқталды: код $code, $(date -u +%FT%TZ) ===" >> "$R/log"
echo $code > "$R/exit"; rm -f "$R/pid"
RUN
echo "=== басталды: $(date -u +%FT%TZ) | $(head -1 /content/.t4-rev 2>/dev/null) ===" >> "$R/log"
setsid nohup bash "$R/runner.sh" "$R" >/dev/null 2>&1 </dev/null &
echo $! > "$R/pid"
sleep 4
if [ -f "$R/exit" ]; then echo "[t4] бірден тоқтады:"; else echo "[t4] '$N' фонда жүріп тұр:"; fi
tail -n 15 "$R/log"
EOF
  mkdir -p "$LOCAL/$name"
  T4_SESSION="$S" setsid nohup bash "$ME" watch "$name" >>"$LOCAL/$name/watch.log" 2>&1 </dev/null &
  say "нәтиже $((SYNC_SEC/60)) минут сайын осында түседі: $LOCAL/$name (ноутбук қосулы тұрсын)"
}

cmd_log() {
  check_name "${1:-}"; need_session
  local n="${2:-40}"; [[ "$n" =~ ^[0-9]+$ ]] || die "жол саны сан болуы керек"
  rsh "tail -n $n \$RUNS/$1/log"
}

# Жұмсақ тоқтату: алдымен STOP файлы (rustgpt checkpoint сақтауы үшін), --kill болса SIGTERM
cmd_halt() {
  check_name "${1:-}"; need_session
  rscript "$1" "${2:-}" <<'EOF'
R="$RUNS/$1"
P=$(cat "$R/pid" 2>/dev/null) && kill -0 "$P" 2>/dev/null || { echo "[t4] '$1' жүріп тұрған жоқ"; exit 0; }
if [ "$2" = --kill ]; then
  C=$(pgrep -P "$P" -f "$R/cmd" | head -1)
  # Команданың өзін және балаларын тоқтатады
  [ -n "$C" ] && { pkill -TERM -P "$C"; kill -TERM "$C" 2>/dev/null; }
else
  # rustgpt-gpu STOP-ты өз --out бумасынан іздейді. Ол бума алғашқы сақтауға дейін жоқ болуы мүмкін
  # (--save-interval 0), сондықтан команданың --out/--resume жолдарын жасап, әрқайсысына STOP қоямыз.
  D=("$R/out")
  while IFS= read -r d; do
    d=${d//[\"\']/}; d=${d//\$\{OUT\}/$R/out}; d=${d//\$OUT/$R/out}
    case "$d" in /*) D+=("$d") ;; *) D+=("$SRC/$d") ;; esac
  done < <(grep -oP -- '--(out|resume)[ =]\K[^ ;&|]+' "$R/cmd")
  for d in "${D[@]}"; do mkdir -p "$d" && touch "$d/STOP" && echo "[t4] STOP: $d/STOP"; done
fi
for _ in $(seq 60); do [ -f "$R/exit" ] && { echo "[t4] тоқтады"; for d in "${D[@]:-$R/out}"; do rm -f "$d/STOP"; done; exit 0; }; sleep 2; done
echo "[t4] 2 минутта тоқтамады. log қараңыз немесе: halt $1 --kill"; exit 1
EOF
  [ $? -eq 0 ] || return 1
  need_rsync; pull_run "$1" all && say "соңғы нәтиже ноутбукте: $LOCAL/$1"
}

cmd_status() {
  colab sessions </dev/null
  have_session || return 0
  rscript <<'EOF'
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
echo "код: $(head -1 /content/.t4-rev 2>/dev/null || echo жоқ)"
df -h /content | awk 'NR==2{print "диск бос: "$4}'
for r in "$RUNS"/*/; do
  [ -d "$r" ] || continue; n=$(basename "$r")
  if [ -f "$r/exit" ]; then s="бітті, код $(cat "$r/exit")"
  elif kill -0 "$(cat "$r/pid" 2>/dev/null)" 2>/dev/null; then s="ЖҮРІП ТҰР"; else s="үзілген"; fi
  echo "run $n: $s | $(tail -n 1 "$r/log" 2>/dev/null | cut -c1-150)"
done
exit 0
EOF
}

cmd_down() {
  need_session
  if [ "${1:-}" != --force ]; then
    local st; st=$(cmd_status) || die "күйін тексере алмадым. Бәрібір жабу: down --force"
    grep -q "ЖҮРІП ТҰР" <<<"$st" && die "оқыту жүріп тұр. Алдымен: $0 halt АТАУЫ"
    # Жаппас бұрын барлық нәтижені ноутбукке түсіреді
    local n runs
    runs=$(rsh 'cd $RUNS 2>/dev/null && ls -1 | grep -v "\.part$"; true') || die "run тізімі алынбады"
    [ -z "$runs" ] || need_rsync
    for n in $runs; do
      pull_run "$n" all || die "'$n' толық көшпеді, сессия жабылған жоқ. Бәрібір жабу: down --force"
      say "көшті: $LOCAL/$n"
    done
  fi
  colab stop -s "$S" </dev/null
}

cmd_init() {
  local root; root=$(git rev-parse --show-toplevel 2>/dev/null) || die "rustgpt-gpu репосының ішінен іске қосыңыз"
  mkdir -p "$root/scripts"
  [ "$(realpath "$0")" = "$(realpath -m "$root/scripts/t4.sh")" ] || cp "$0" "$root/scripts/t4.sh"
  chmod +x "$root/scripts/t4.sh"
  # Бар бөлім тексерілген нәтижелермен толықтырылған: оны ескі үлгімен ауыстырмаймыз
  if grep -qs '^## Colab T4' "$root/CLAUDE.md"; then
    say "CLAUDE.md-де 'Colab T4' бөлімі бар, өзгертілмеді"; say "дайын: $root/scripts/t4.sh"; return 0
  fi
  cat >> "$root/CLAUDE.md" <<'EOF'

## Colab T4 (scripts/t4.sh)

GPU тесттері мен оқыту Colab-тың тегін T4-інде (sm_75, bf16/cp.async/FP8 жоқ) `scripts/t4.sh` арқылы жүреді.

Тәртібі: `up` → `push` → `build` → `test` немесе `run '...'` → `bg АТАУ '...'` → `log АТАУ` → `down`

- `push` commit-сіз өзгерістерді де жібереді, .gitignore ішіндегіні жібермейді. Код осы ноутбукте ғана өзгертіледі, Colab-та емес.
- Ұзақ оқыту тек `bg` арқылы. Нәтиже `$OUT` бумасына жазылсын, ол ноутбуктегі `~/colab-runs/АТАУ/` бумасына 10 минут сайын түседі. `$OUT` қашықта ашылуы үшін команданы бір тырнақшаға ал.
- Сол атаумен `bg` қайта берілсе, жаңа VM-де де алдыңғы `$OUT` ноутбуктен қалпына келеді. Жалғастыру жалаушасын (`--resume`) команданың өзіне қос.
- Бұрын көрмеген жалаушаны ойдан жазба, алдымен `run './target/release/<binary> --help'`.
- Квота шектеулі: компиляция қатесін алдымен жергілікті `cargo check`-пен тап, содан кейін ғана T4 аш. Жұмыс біткенде `down`.
- `Allocation refused` шықса, қайталай берме, адамға хабарла.
- Адамнан сұрамай: `down --force`, `halt --kill`, `[?]` сессияны жабу, `~/colab-runs` ішінен файл өшіру — болмайды.
- `colab repl`, `colab auth`, командасыз `colab ssh` іске қоспа: олар адамға арналған, қатып қалады.
EOF
  say "CLAUDE.md-ге 'Colab T4' бөлімі жазылды"
  say "дайын: $root/scripts/t4.sh"
}

cmd_help() {
  cat <<'EOF'
t4.sh — Colab T4 басқару
  init                  скриптті репоға көшіріп, CLAUDE.md-ге нұсқаулық қосу (бір рет)
  up                    T4 ашу (ашық болса, соны қолдану) 
  push                  осы репоның кодын жіберу
  build [cargo аргум.]  cargo build --release
  test [АТАУ]           scripts/colab_t4.sh тесттері фонда (bg АТАУ, әдепкі test)
  run 'КОМАНДА'         /content/src ішінде қысқа команда
  bg АТАУ 'КОМАНДА'     фонда оқыту; $OUT бумасы ноутбукке 10 мин сайын түседі
  log АТАУ [ЖОЛ]        логтың соңы
  pull АТАУ             нәтижені қазір ноутбукке түсіру
  halt АТАУ [--kill]    STOP файлымен жұмсақ тоқтату; --kill: SIGTERM
  status                GPU, код нұсқасы, run-дар
  down [--force]        бәрін ноутбукке түсіріп, сессияны жабу
EOF
}

c="${1:-help}"; [ $# -gt 0 ] && shift
case "$c" in
  init|up|push|build|test|run|bg|log|pull|watch|halt|status|down|help) "cmd_$c" "$@" ;;
  _rsh) shift; exec flock "$LOCK" colab ssh -s "$S" -- "$*" ;;   # rsync ішкі шақыруы
  *) cmd_help; exit 2 ;;
esac
exit
}
