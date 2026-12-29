#!/bin/bash
set -eu
a=analysis_outputs/gp_functional_v8
for stage in 'anchors' 'design' 'account' 'shared' 'bounds' 'paired infer' 'bank' 'edit' 'paired price' 'continuations'
do
   file=$a/logs/smoke_${stage// /_}.json
   if ! test -f "$file"; then
       bash pomo_lehd_interpretability/gpf8/stage.sh "$stage pilot"
       date -u +"%s" >"$file"
   fi
done
