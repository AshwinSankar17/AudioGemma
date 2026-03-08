#!/bin/bash
# Headless remote evaluation launcher with file-based queuing
# Usage: ./remote_eval_launcher.sh WORKSPACE_DIR ENV_ACTIVATE_CMD MODEL_PATH EVAL_MANIFEST B64_TEMPLATE OUTPUT_FILE WANDB_RUN_ID WANDB_PROJECT GLOBAL_STEP

WORKSPACE_DIR="$1"
ENV_ACTIVATE_CMD="$2"
MODEL_PATH="$3"
EVAL_MANIFEST="$4"
B64_TEMPLATE="$5"
OUTPUT_FILE="$6"
WANDB_RUN_ID="$7"
WANDB_PROJECT="$8"
GLOBAL_STEP="$9"

cd "$WORKSPACE_DIR" || exit 1

# Define queue file
QUEUE_FILE="$WORKSPACE_DIR/eval_queue.txt"
LOCK_FILE="$WORKSPACE_DIR/eval_lock.lck"

# Atomic queue append
flock -x "$LOCK_FILE" -c "echo '$MODEL_PATH|$EVAL_MANIFEST|$B64_TEMPLATE|$OUTPUT_FILE|$WANDB_RUN_ID|$WANDB_PROJECT|$GLOBAL_STEP' >> '$QUEUE_FILE'"

# Check if worker is already running via a separate lock
WORKER_LOCK="$WORKSPACE_DIR/eval_worker.lck"
(
    # Try to get an exclusive lock; if it fails (exit 1), another worker is already running.
    flock -n 9 || exit 1
    
    # Activate environment
    eval "$ENV_ACTIVATE_CMD"
    
    # Process queue sequentially
    while true; do
        # Atomic pop from queue
        flock -x "$LOCK_FILE" -c 'head -n 1 "$QUEUE_FILE" > "$WORKSPACE_DIR/eval_current.tmp" && sed -i "1d" "$QUEUE_FILE"'
        
        # Read the item
        ITEM=$(cat "$WORKSPACE_DIR/eval_current.tmp")
        if [ -z "$ITEM" ]; then
            break # Queue empty
        fi
        
        # Parse fields
        IFS='|' read -r C_MODEL_PATH C_EVAL_MANIFEST C_B64_TEMPLATE C_OUTPUT_FILE C_WANDB_RUN_ID C_WANDB_PROJECT C_GLOBAL_STEP <<< "$ITEM"
        
        echo "Processing evaluation for: $C_MODEL_PATH on manifest $C_EVAL_MANIFEST"
        
        # Run evaluation (blocking inside this worker loop)
        python scripts/run_evals.py \
            --model_path "$C_MODEL_PATH" \
            --eval_manifest "$C_EVAL_MANIFEST" \
            --b64_template "$C_B64_TEMPLATE" \
            --output_file "$C_OUTPUT_FILE" \
            --wandb_run_id "$C_WANDB_RUN_ID" \
            --wandb_project "$C_WANDB_PROJECT" \
            --global_step "$C_GLOBAL_STEP" >> "${C_MODEL_PATH}/eval_log.txt" 2>&1
            
    done
) 9> "$WORKER_LOCK" &
# The ampersand puts the worker in the background, allowing the SSH call to return immediately.
