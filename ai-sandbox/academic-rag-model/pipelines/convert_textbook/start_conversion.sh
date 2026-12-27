#!/usr/bin/env bash
# start_conversion.sh
# Launches convert_textbook.py inside a detached tmux session on this VM, so
# the job survives a dropped SSH/IAP connection instead of dying with it --
# see Step 3.3 in README.md's Full usage guide section. Runs on the VM itself
# (scp'd there alongside marker_setup.sh), invoked with a single simple
# `gcloud compute ssh ... --command="bash ~/start_conversion.sh ..."` line
# from the docker container -- deliberately no heredoc, no multi-line paste
# required, after a real mid-paste mixup (a second, unrelated command line
# ended up inside a heredoc body and got executed on the VM instead of the
# docker container it was meant for).
#
# Usage: bash ~/start_conversion.sh [--keep-vllm] <output-gcs-path> <input-gcs-uri> [<input-gcs-uri> ...]
#
# By default the vLLM server container is deleted when the run ends (success or
# failure) and at the start of the next one, so nothing holds the GPU. Pass
# --keep-vllm only when you know for certain another batch will be started
# right after this one on the same VM: the container is left running, and the
# next launch with --keep-vllm reuses it and skips the ~5 minute server start-up.
# A retry after a failure always clears it first, and a launch without the flag
# deletes it. Remember to launch the last batch without --keep-vllm.
set -e

KEEP_VLLM=0
if [ "$1" = "--keep-vllm" ]; then
    KEEP_VLLM=1
    shift
fi

OUTPUT_PATH="$1"
shift

if [ -z "$OUTPUT_PATH" ] || [ "$#" -eq 0 ]; then
    echo "Usage: bash ~/start_conversion.sh [--keep-vllm] <output-gcs-path> <input-gcs-uri> [<input-gcs-uri> ...]" >&2
    exit 1
fi

# Re-quote everything for safe embedding in the tmux pane's own command
# string below (a second layer of shell parsing) -- inputs already survived
# one round of %q-quoting to get here as clean positional args, but
# embedding them via a plain $*/"$@" into another string would un-escape
# them again (e.g. a filename with a space would get word-split apart by
# the pane's shell).
REQUOTED_INPUTS=$(printf '%q ' "$@")
REQUOTED_OUTPUT=$(printf '%q' "$OUTPUT_PATH")

# Cleans up leftover inference-server state from a prior crashed/killed run.
# A killed/crashed/reset "convert" session leaves its vLLM inference server
# container running -- Docker containers aren't tied to the tmux session
# that started them, so `tmux kill-session -t convert` (or a VM reset)
# never stops it. The lock purge below only clears a lock FILE, not the
# actual container. Confirmed live: after two kill/relaunch cycles in one
# session (excluding then re-including a book, then a hard reset), TWO
# separate `surya-vllm-*` containers were found still running, each holding
# its own full copy of the model's GPU memory (16.2GB + 6.2GB out of the
# L4's 23GB total) -- the combined footprint left no headroom for real
# page processing, and every page from that point on silently failed over
# to the bare PyPDF fallback with a CUDA out-of-memory error, not a fatal
# one.
#
# surya 0.2x used to start a standalone `surya.ocr_error.server` process on the
# host as well, and this function killed it. surya-ocr 0.24.1 (marker-pdf 2.2.1,
# checked 2026-12-26) has no such module, so that step was removed. If a future
# surya brings a host-side server back, `nvidia-smi` showing a python process
# after "convert" is killed is the sign to add it again.
#
# Note: this removes the vLLM container at the start of EVERY invocation, so each
# invocation pays the ~5 minute server start-up again. Convert all books in one
# invocation (several inputs on one command line) rather than one per book.
#
# Exported (not just defined) so the retry loop below can call it from
# inside the fresh bash process tmux spawns for the "convert" session.
cleanup_stale_inference_state() {
    sudo rm -f /root/.cache/datalab/surya/vllm_server.lock

    local stale_containers
    stale_containers=$(sudo docker ps -aq --filter "name=surya-vllm-")
    if [ -n "$stale_containers" ]; then
        echo "[System] Removing stale vLLM server container(s): $stale_containers"
        sudo docker rm -f $stale_containers
    fi
}
export -f cleanup_stale_inference_state

# Auto-restart watchdog: convert_textbook.py now exits non-zero both when
# it detects its own local inference server went dead mid-chunk (the
# degraded-chunk check) and when Docker/the OS kills that server out from
# under it externally (a system-RAM OOM-kill, an orphaned-container VRAM
# exhaustion, or the occasional unexplained container "TaskDelete"). Every
# one of those four confirmed incidents in one real batch this session
# needed a human or an external agent to notice the dead process and
# manually clean up + relaunch. This loop does that automatically instead,
# up to MAX_RETRIES times, before giving up and letting the run end (so
# the "autostop" watcher, if armed, still shuts the VM down rather than
# leaving it running idle forever on a genuinely broken environment).
# Already-completed chunks are skipped on each retry via their .done
# markers, so a retry only redoes the chunk that was in flight.
MAX_RETRIES=5
RETRY_DELAY_S=15
RAM_SAMPLE_INTERVAL_S=15
export MAX_RETRIES RETRY_DELAY_S RAM_SAMPLE_INTERVAL_S REQUOTED_INPUTS REQUOTED_OUTPUT KEEP_VLLM

run_conversion_with_retries() {
    local attempt=1
    local exit_code=1
    while [ "$attempt" -le "$MAX_RETRIES" ]; do
        echo "[System] Conversion attempt $attempt of $MAX_RETRIES."
        if [ "$KEEP_VLLM" = "1" ] && [ "$attempt" -eq 1 ] \
                && [ -n "$(sudo docker ps -q --filter 'name=surya-vllm-')" ]; then
            echo "[System] --keep-vllm: reusing the running vLLM server container."
        else
            cleanup_stale_inference_state
        fi
        cd ~/academic-rag-model
        # eval, not a bare expansion: REQUOTED_* hold %q-escaped words (a name like
        # `my\ book.pdf`), and a plain $VAR expansion would split them at the space
        # and keep the backslash. eval re-parses the escapes into single arguments.
        eval "SURYA_INFERENCE_KEEP_ALIVE=$KEEP_VLLM python3 -u -m pipelines.convert_textbook.convert_textbook $REQUOTED_INPUTS --output $REQUOTED_OUTPUT"
        exit_code=$?

        if [ "$exit_code" -eq 0 ]; then
            echo "[System] Conversion finished successfully on attempt $attempt."
            return 0
        fi

        echo "[System] Conversion exited with code $exit_code on attempt $attempt."
        if [ "$attempt" -eq "$MAX_RETRIES" ]; then
            echo "[System] FATAL: giving up after $MAX_RETRIES attempts. This needs manual"
            echo "[System] investigation -- see the debugging appendix in"
            echo "[System] AGENT_INSTRUCTIONS.md."
            return "$exit_code"
        fi

        echo "[System] Retrying in ${RETRY_DELAY_S}s (already-completed chunks will be skipped)."
        sleep "$RETRY_DELAY_S"
        attempt=$((attempt + 1))
    done
    return "$exit_code"
}
export -f run_conversion_with_retries

# Background RAM sampler: records system-wide `free -m` readings for the
# whole lifetime of run_conversion_with_retries (spanning every retry
# attempt, not restarted per attempt), so a downstream correlation step
# (textbook/vm_sizing_log.py) can find the peak RAM used during any given
# book's conversion window. Truncated once here, matching the same
# `: > ~/convert_log.txt` pattern already used below for the main log, so
# a fresh launch never mixes samples from an unrelated earlier batch.
run_conversion_with_ram_sampling() {
    : > ~/ram_sampling_log.txt
    (
        while true; do
            echo "$(date +%s) $(free -m | awk '/^Mem:/{print $2, $3, $4, $6, $7}')"
            sleep "$RAM_SAMPLE_INTERVAL_S"
        done
    ) >> ~/ram_sampling_log.txt &
    local sampler_pid=$!

    run_conversion_with_retries
    local result=$?

    kill "$sampler_pid" 2>/dev/null || true
    if [ "$KEEP_VLLM" != "1" ]; then
        cleanup_stale_inference_state
        echo "[System] vLLM server container removed (no --keep-vllm)."
    elif [ "$result" -ne 0 ]; then
        cleanup_stale_inference_state
        echo "[System] Conversion failed, so the vLLM container was removed even with --keep-vllm."
    else
        echo "[System] --keep-vllm: vLLM server container left running for the next batch."
    fi
    return "$result"
}
export -f run_conversion_with_ram_sampling

echo "[System] Starting document extraction inside a detached tmux session."
tmux kill-session -t convert 2>/dev/null || true
# Truncate rather than let the first attempt append to a stale log from an
# unrelated earlier launch -- retries WITHIN this run still append (-a
# inside the loop), so one launch's full retry history stays in one file.
: > ~/convert_log.txt
tmux new-session -d -s convert "KEEP_VLLM=$KEEP_VLLM run_conversion_with_ram_sampling 2>&1 | tee -a ~/convert_log.txt"

echo "[System] Started -- this connection can drop safely now."
echo "[System] Check progress: gcloud compute ssh \$VM_INSTANCE_NAME --zone=\$GCP_ZONE --tunnel-through-iap --command=\"tail -n 40 ~/convert_log.txt\""
