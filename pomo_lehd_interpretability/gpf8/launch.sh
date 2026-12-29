#!/bin/bash
set -eu
cd /home/haozou/blade-nco-mainline
unit="gpf8-$1-$(date +%s)"
exec systemd-run --user --unit="$unit" --working-directory="$PWD" --property=RuntimeMaxSec="$((1798797039-$(date +%s)))" --property=KillMode=control-group --property=Nice=6 --property=Restart=on-failure --property=RestartSec=25 --property=StartLimitIntervalSec=259200 --property=StartLimitBurst=3 --setenv=PATH=/home/haozou/.local/bin:/usr/local/bin:/usr/bin:/bin --setenv=GPF_UNIT="$unit" --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MPLCONFIGDIR=/tmp/gpf8-mpl --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=NCPU=112 /usr/bin/python3 -B -u -m pomo_lehd_interpretability.gpf8 "$@"
