#!/usr/bin/env bash
# Generic queue supervisor: runs a queue script with logging, timing, and
# exit-code capture.  Designed to be started via systemd-run so the queue
# survives SSH disconnects.
#
#   supervisor.sh QUEUE_SCRIPT [QUEUE_ARGS...]
#
# The supervisor logs to ~/supervisor_<unit>.log alongside the queue's own logs.
# It does NOT shutdown the box on completion — the caller decides when to stop.
set -u

QUEUE_SCRIPT=$1; shift
QUEUE_ARGS=("$@")

LOGFILE="$HOME/supervisor_$(basename "$QUEUE_SCRIPT" .sh).log"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGFILE"; }

log "supervisor start: $QUEUE_SCRIPT ${QUEUE_ARGS[*]:-}"
log "PID=$$  PPID=$PPID  USER=$(whoami)  HOST=$(hostname)"
log "queue script: $(readlink -f "$QUEUE_SCRIPT")"

T0=$(date +%s)
bash "$QUEUE_SCRIPT" "${QUEUE_ARGS[@]}" >> "$LOGFILE" 2>&1
RC=$?
T1=$(date +%s)
ELAPSED=$(( T1 - T0 ))
HOURS=$(echo "scale=1; $ELAPSED / 3600" | bc)

log "supervisor done: rc=$RC  wall=${ELAPSED}s (${HOURS}h)"
exit $RC
