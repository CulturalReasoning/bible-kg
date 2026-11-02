#!/bin/bash

# The agentic intertextuality harness against the DeepSeek API.
#
# No GPU is needed: the work is a long sequence of API calls, and the run is
# resumable, so --time can be shorter than the whole grid and the job restarted
# until it finishes. Every task writes its own record as soon as it ends, and a
# task that already has a record is skipped on the next run.
#
# DEEPSEEK_API_KEY is not set here. Export it before submitting, or put it in a
# file you source first; the job stops immediately if it is missing rather than
# failing one task at a time.
#
#   export DEEPSEEK_API_KEY=sk-...
#   sbatch intertext_job.sh
#
# Three deliberate differences from llm_bws_job.sh: logs/ is created (SLURM
# cannot open its output file otherwise, and it does not exist in a fresh
# clone), the key is checked, and the exit code is propagated -- the older
# scripts echo $EXIT and then exit 0, so a failed job looks successful.

#SBATCH --job-name=intertext
#SBATCH --account=iscrc_coita            # Use lowercase as seen in saldo/sshare
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/intertext_%j.out
#SBATCH --error=logs/intertext_%j.err

module purge
module load profile/deeplrn
source /leonardo/home/userexternal/szhang01/anaconda3/bin/activate
conda activate cure

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONIOENCODING=utf-8          # the records and prompts are Danish

mkdir -p logs

SPEC=${SPEC:-data/LLM_annotations/intertext/spec.json}
RUN_ID=${RUN_ID:-run1}
MODEL=${MODEL:-deepseek-flash}
# one worker is a task in flight at a time; a task is minutes long, so this
# mostly buys overlap on the API's latency rather than raw throughput
WORKERS=${WORKERS:-8}

if [ -z "$DEEPSEEK_API_KEY" ]; then
    echo "DEEPSEEK_API_KEY is not set - export it before submitting" >&2
    echo "  export DEEPSEEK_API_KEY=sk-..." >&2
    exit 1
fi

if [ ! -f "$SPEC" ]; then
    echo "no spec at $SPEC - write one with:" >&2
    echo "  python -m scripts.build_intertext_chunks --books 2joh mark" >&2
    exit 1
fi

echo "---------------------------------------"
echo "Starting the job"
echo "Time:  $(date)"
echo "Spec:  $SPEC"
echo "Run:   $RUN_ID (model $MODEL, $WORKERS workers)"
echo "---------------------------------------"

python -m scripts.run_intertext \
    --spec "$SPEC" --run-id "$RUN_ID" --model "$MODEL" --workers "$WORKERS"
EXIT=$?

echo "finished with exit code $EXIT"
exit $EXIT
