set -euo pipefail
cd "$HOME/halo-run"
test -f results/run_end
test -z "$(docker ps -q)"
test "$(git -C stock rev-parse HEAD)" = db5cca3f2f529557a50dc9c76d116469dfbbdb32
test "$(git -C verified rev-parse HEAD)" = 7fa0cb82075944baae4c391cd16f86aac2fc66f4
for arm in "$@"; do
  folder=verified
  flags=$(cut -d' ' -f2-8 quick.txt)
  case "$arm" in
    stock) folder=stock; flags="";;
    compact) ;;
    residual) flags="$flags HALO_INKLING2_REUSE_DOTS=1";;
    candidate) flags="$flags HALO_INKLING2_REUSE_DOTS=1 HALO_INKLING2_SCALED_VJP=1";;
    *) exit 1;;
  esac
  date -u
  test -z "$(git -C "$folder" status --porcelain)"
  bash launch.sh "$folder" "env $flags python /probes/angle.py $arm" >"results/$arm.log" 2>&1 || { tail -c 1140 "results/$arm.log"; exit 1; }
  tail -1 "results/$arm.log"
done
