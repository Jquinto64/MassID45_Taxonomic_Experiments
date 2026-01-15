#!/bin/bash
#SBATCH --gres=gpu:l40s:1   # request GPU(s)
#SBATCH --cpus-per-task=4   # number of CPU cores
#SBATCH --mem=16G           # memory per node
#SBATCH --array=0           # array value (for running multiple seeds, etc)
#SBATCH --time=8:00:00
#SBATCH --output=slogs/%x_%A-%a_%n-%t.out
                            # %x=job-name, %A=job ID, %a=array value, %n=node rank, %t=task rank, %N=hostname
                            # Note: You must manually create output directory "slogs" 
#SBATCH --open-mode=append  # Use append mode otherwise preemption resets the checkpoint file
#SBATCH --job-name=lifeplan_cropped_tax_training_naflexvit_100_epochs_no_rope_FOCAL_default_params_EVA02_iNat_NO_AUGS
#SBATCH --exclude=kn096

ENV_NAME=naflexvit
module load python/3.11.5 
module load cuda/12.6
module load arrow/21.0.0
module load gcc
module load opencv
source /home/jquinto/projects/aip-gwtaylor/jquinto/virtualenvs/$ENV_NAME/bin/activate

# Debugging outputs
pwd
python --version
pip freeze

############################### NAFLEXVIT TRAINING COMMAND ->  REQUIRES SINGLE-GPU:  4 cpus-per-task, 16G, 1 GPU ############################### 
python train_naflex.py /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
    --model naflexvit_base_patch16_parfac_gap \
    --pretrained \
    --num-classes 34 \
    --amp --amp-dtype bfloat16 \
    --batch-size 64 \
    --opt nadamw --lr 3e-5 --warmup-lr 0 \
    --sched-on-updates \
    --weight-decay 0.1 \
    --drop-path 0.2 \
    --aa rand-m7-mstd0.5-inc1 \
    --naflex-loader \
    --naflex-train-seq-lens 128 256 576 784 1024 \
    --naflex-max-seq-len 576 \
    --scale 1.0 1.0 \
    --ratio 0.95 1.05 \
    --hflip 0.5 --vflip 0.5 \
    --workers 8 \
    --epochs 50 \
    --experiment insect_finetune_fold0_no_rope_50_epochs_FOCAL_default_params_3e-5 \
    --focal

############################### FINE-TUNING EVA-02 pretrained on iNAT #########################################################
# python train_naflex.py /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
#     --model hf_hub:timm/eva02_large_patch14_clip_336.merged2b_ft_inat21 \
#     --model-kwargs use_naflex=True \
#     --pretrained \
#     --num-classes 34 \
#     --amp \
#     --batch-size 10 \
#     --opt adamw --lr 1.25e-5 --warmup-lr 0 \
#     --clip-grad 1.0 \
#     --opt-eps 1e-6 \
#     --grad-accum-steps 10 \
#     --sched-on-updates \
#     --weight-decay 0.01 \
#     --layer-decay 0.8 \
#     --naflex-loader \
#     --naflex-train-seq-lens 128 256 576 784 1024 \
#     --naflex-max-seq-len 576 \
#     --workers 8 \
#     --epochs 200 \
#     --experiment insect_finetune_fold0_no_rope_200_epochs_FOCAL_default_params_EVA02_iNat \
#     --focal    
#     --aa rand-m7-mstd0.5-inc1 \
#     --scale 1.0 1.0 \
#     --ratio 0.95 1.05 \
#     --hflip 0.5 --vflip 0.5 

