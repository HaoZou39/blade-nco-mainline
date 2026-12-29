#!/bin/bash
set -eu
a=analysis_outputs/gp_functional_v8
m=pomo_lehd_interpretability.gpf8
for task in "$@"; do
   mod="${task% *}"
   j="${task// /_}"
   if ! /usr/bin/python3 -B -u -m "$m.${task%% *}" ${task#* } >"$a/logs/$j.log" 2>&1; then
      tail -20 "$a/logs/$j.log"
      exit 1
   fi
   tail -2 "$a/logs/$j.log"
done
