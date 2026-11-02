#!/bin/bash


#SBATCH --job-name=cure
#SBATCH --account=iscrc_coita            # Use lowercase as seen in saldo/sshare
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs/cure_%j.out
#SBATCH --error=logs/cure_%j.err

module purge
module load profile/deeplrn
source /leonardo/home/userexternal/szhang01/anaconda3/bin/activate
conda activate cure

# Optional: Set environment variables for performance tuning
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # Set OpenMP threads per task
export NCCL_DEBUG=INFO                        # Enable NCCL debugging (for multi-GPU communication)
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "---------------------------------------"
echo "Starting the job"
echo "Time: $(date)"
echo "---------------------------------------"

python -m scripts.run_dense_finetune --models codefuse-ai/F2LLM-v2-1.7B
EXIT=$?
echo "finished with exit code $EXIT"


