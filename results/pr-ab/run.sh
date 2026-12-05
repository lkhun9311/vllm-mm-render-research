#!/bin/bash
# End-to-end render-server A/B: unmodified main vs the branch, mode "none", 30 requests per setup.
# MAIN_SRC and BRANCH_SRC are vLLM checkouts of main and of the branch; PY is a Python with vLLM's CPU dependencies.
: "${MAIN_SRC:?}" "${BRANCH_SRC:?}" "${PY:?}"
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=$HERE/results/pr-ab
mkdir -p $R
E=$HERE/profile/render_e2e.py
fail=0
export VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1
for m in "Qwen/Qwen2.5-VL-3B-Instruct qwen25vl" "Qwen/Qwen3-VL-2B-Instruct qwen3vl"; do
  set -- $m
  for suite in base ext; do
    for side in main branch; do
      W=$([ $side = main ] && echo "$MAIN_SRC" || echo "$BRANCH_SRC")
      (cd $W && PYTHONPATH=$W $PY $E --model $1 --suite $suite --modes none --repeats 30 --no-hf-time \
         --save-responses $R/responses/$2-$suite-$side --out $R/$2-$suite-$side.json > /dev/null 2>&1)
      rc=$?
      echo "$2 $suite $side exit=$rc load=$(cut -d' ' -f1 /proc/loadavg)"
      [ $rc -eq 0 ] || fail=1
    done
  done
done
exit $fail
