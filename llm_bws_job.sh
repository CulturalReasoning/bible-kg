#!/bin/bash

# LLM best-worst-scaling annotation with munin-qwen3.5-9B on a GPU node.
# The node has no internet access, so the model is loaded from the local
# snapshot at $MODEL (downloaded beforehand, e.g. with huggingface-cli).
# The model also runs without the fused attention kernels; transformers then
# warns "falling back to its reference PyTorch implementation", which is
# correct but slower. To speed it up, install the kernels once from a node
# with internet access:
#   conda activate cure
#   pip install causal-conv1d flash-linear-attention
# To annotate with the DeepSeek API instead (or as well), change the python
# line: python -m scripts.run_llm_bws --backend deepseek   (needs DEEPSEEK_API_KEY)
#       python -m scripts.run_llm_bws --backend both

#SBATCH --job-name=bws_llm
#SBATCH --account=iscrc_coita            # Use lowercase as seen in saldo/sshare
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/bws_llm_%j.out
#SBATCH --error=logs/bws_llm_%j.err

module purge
module load profile/deeplrn
source /leonardo/home/userexternal/szhang01/anaconda3/bin/activate
conda activate cure

# Optional: Set environment variables for performance tuning
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # Set OpenMP threads per task
export NCCL_DEBUG=INFO                        # Enable NCCL debugging (for multi-GPU communication)
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

MODEL=/leonardo_work/IscrC_CoIta/bible-kg/munin-qwen3.5-9B

echo "---------------------------------------"
echo "Starting the job"
echo "Time: $(date)"
echo "Model: $MODEL"
echo "---------------------------------------"

python -m scripts.run_llm_bws --backend munin --munin-model "$MODEL"
EXIT=$?
echo "finished with exit code $EXIT"
