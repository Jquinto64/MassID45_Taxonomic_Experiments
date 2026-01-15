#!/bin/bash
#SBATCH --gres=gpu:l40s:1   # request GPU(s)
#SBATCH --cpus-per-task=4   # number of CPU cores
#SBATCH --mem=12G           # memory per node
#SBATCH --array=0           # array value (for running multiple seeds, etc)
#SBATCH --time=8:00:00
#SBATCH --output=slogs/%x_%A-%a_%n-%t.out
                            # %x=job-name, %A=job ID, %a=array value, %n=node rank, %t=task rank, %N=hostname
                            # Note: You must manually create output directory "slogs" 
#SBATCH --open-mode=append  # Use append mode otherwise preemption resets the checkpoint file
#SBATCH --job-name=lifeplan_cropped_tax_inference_naflexvit_no_rope_TEST_200_epochs_FOCAL_default_params_EVA02_iNat_ORDER_LVL_ORDER_LVL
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

################ IF USING NON-ROPE MODEL - USE MAX SEQ LEN CORRESPONDING TO PRETRAINED WEIGHTS (576 OR 384 x 384 w/ patch size 16) ######################
python validate_naflex.py /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
    --model naflexvit_base_patch16_parfac_gap \
    --checkpoint /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/output/train/insect_finetune_fold0_no_rope_50_epochs_CE_default_params_3e-5/model_best.pth.tar \
    --num-classes 34 \
    --fold 0 \
    --batch-size 32 \
    --amp \
    --naflex-loader \
    --naflex-max-seq-len 576 \
    --input-size 3 384 384 \
    --split test

python validate_naflex.py /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
    --model naflexvit_base_patch16_parfac_gap \
    --checkpoint /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/output/train/insect_finetune_fold0_no_rope_50_epochs_FOCAL_default_params_3e-5/model_best.pth.tar \
    --num-classes 34 \
    --fold 0 \
    --batch-size 32 \
    --amp \
    --naflex-loader \
    --naflex-max-seq-len 576 \
    --input-size 3 384 384 \
    --split test

################################# IF USING THE EVA-iNAT MODEL ####################################################
python validate_naflex.py /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
    --model hf_hub:timm/eva02_large_patch14_clip_336.merged2b_ft_inat21 \
    --checkpoint /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/output/train/insect_finetune_fold0_no_rope_200_epochs_FOCAL_default_params_EVA02_iNat/model_best.pth.tar \
    --num-classes 34 \
    --fold 0 \
    --batch-size 10 \
    --amp \
    --naflex-loader \
    --naflex-max-seq-len 576 \
    --input-size 3 336 336 \
    --model-kwargs use_naflex=True \
    --split test
