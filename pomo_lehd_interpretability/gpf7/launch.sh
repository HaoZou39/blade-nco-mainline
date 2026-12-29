#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
unit="gpf7-$(date +%s)"
exec systemd-run --user --unit="$unit" --working-directory="$PWD" --property=RuntimeMaxSec="$((1798773966-$(date +%s)))" --property=KillMode=control-group --property=Nice=5 --setenv=PATH="$PATH" --setenv=GPF_UNIT="$unit" --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MPLCONFIGDIR=/tmp/gpf7-mpl --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=NCPU=96 /usr/bin/python3 -B -u -m pomo_lehd_interpretability.gpf7.queue "$1"
