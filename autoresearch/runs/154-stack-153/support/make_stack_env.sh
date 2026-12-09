#!/usr/bin/env bash
# (154) compose a stacked four-hour env: f7b's recipe + f5r fixes + run-154 components. Usage: make_stack_env.sh NAME GROWTH LATE3
#   GROWTH: none | fresh411 | copy411 | copy315    LATE3: 0 | 1      -> support/envs/stack-NAME-4h.env
set -eu
name=$1; growth=$2; late3=$3
R=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs
out=$R/154-stack-153/support/envs/stack-$name-4h.env
{
  echo "# (154) stacked four-hour candidate $name (generated $(date -u +%FT%TZ) by support/make_stack_env.sh $*): f7b's recipe"
  echo "# (153-qapack-152/support/f7b-4h.env) + zero-byte mask + adaptive reserve probe + streamed save + late case folding"
  echo "# + growth=$growth + late3=$late3. Source: run 154 train.py (b4b10d08 or later, all R154 switches default off)."
  grep -v '^#' $R/153-qapack-152/support/f7b-4h.env | grep -v '^$'
  echo "R153_ZB_MASK='1'"
  echo "R153_SAVE_PROBE_GB='8'"
  echo "R154_STREAM_SAVE='1'"
  echo "R154_CASE_LATE='0.75'"
  case $growth in
    none) ;;
    fresh411) printf "R154_GROW='4-11'\nR154_GROW_AT='0.25'\n" ;;
    copy411) printf "R154_GROW='4-11'\nR154_GROW_AT='0.25'\nR154_GROW_INIT='copy'\n" ;;
    copy315) printf "R154_GROW='3-15'\nR154_GROW_DEC='1'\nR154_GROW_AT='0.25'\nR154_GROW_INIT='copy'\n" ;;
    *) echo "bad growth $growth" >&2; exit 2 ;;
  esac
  [ "$late3" = 1 ] && printf "R154_ROW_LATE='1'\nR154_WD_LATE='sq'\nR154_ADAM_COOL='0.3'\n"
  true
} > $out
echo "$out ($(grep -vc '^#' $out) switches)"
