#!/bin/bash
# #50411 check: default (device normalize on), --mm-device-do-normalize false, and the size-only stub.
# VLLM_SRC is a vLLM checkout; PY is a Python with vLLM's CPU dependencies.
# Each call runs two rounds in opposite orders; the published table used FIRST_ROUND=1, then FIRST_ROUND=3.
FIRST_ROUND=${FIRST_ROUND:-1}
: "${VLLM_SRC:?}" "${PY:?}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$VLLM_SRC"
export PYTHONPATH=$PWD VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1
R=$HERE/results/2026-11-22-device-normalize
mkdir -p $R
E=$HERE/profile/render_e2e.py
fail=0
arm() { # model tag arm round
  case $3 in
    on) extra="" ;;
    off) extra="--server-arg=--no-mm-device-do-normalize" ;;
    stub) extra="--stub" ;;
  esac
  $PY $E --model $1 --suite base --modes none --repeats 7 --no-hf-time $extra \
    --log-kwargs $R/$2-$3-r$4.kwargs --out $R/$2-$3-r$4.json 2>&1 | grep '^{' > /dev/null
  local rc=${PIPESTATUS[0]}
  echo "$2 $3 r$4 exit=$rc"
  [ $rc -eq 0 ] || fail=1
}
for m in "Qwen/Qwen2.5-VL-3B-Instruct qwen25vl" "Qwen/Qwen3-VL-2B-Instruct qwen3vl"; do
  set -- $m
  for a in on off stub; do arm $1 $2 $a $FIRST_ROUND; done
  for a in stub off on; do arm $1 $2 $a $((FIRST_ROUND + 1)); done
done
exit $fail
