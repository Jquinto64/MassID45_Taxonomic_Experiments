#!/bin/bash
#SBATCH --gres=gpu:l40s:1   # request GPU(s)
#SBATCH --cpus-per-task=4   # number of CPU cores
#SBATCH --mem=16G           # memory per node
#SBATCH --array=0           # array value (for running multiple seeds, etc)
#SBATCH --time=4:00:00
#SBATCH --output=slogs/%x_%A-%a_%n-%t.out
                            # %x=job-name, %A=job ID, %a=array value, %n=node rank, %t=task rank, %N=hostname
                            # Note: You must manually create output directory "slogs" 
#SBATCH --open-mode=append  # Use append mode otherwise preemption resets the checkpoint file
#SBATCH --exclude=kn096
#SBATCH --job-name=lifeplan_cropped_tax_inference_tst_128_focal_adamW_onecycle_0.00001_convnext_REPRODUCE
## SBATCH --job-name=lifeplan_cropped_tax_inference_tst_224_focal_adamW_onecycle_0.00001_vitb16_TEST_NO_SCALE

ENV_NAME=md5
module load StdEnv/2020 gcc/9.3.0
module load python/3.10.2
module load cuda/11.8.0
module load opencv/4.8.0
source /home/jquinto/projects/aip-gwtaylor/jquinto/virtualenvs/$ENV_NAME/bin/activate

# Debugging outputs
pwd
python --version
pip freeze


############################ CNN MODELS ############################### 
python inference_single.py --data_name /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
--arch convnext \
--model_path /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/models_resized/lifeplan_cropped_images_tax/convnext/fold_0_best_acc_0.7673_epoch_32.pt \
--batch_size 16 \
--fold 0 \
--split test \
--crop_size 128 \
# --use_scale_aware \

python inference_single.py --data_name /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
--arch resnet \
--model_path /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/models_resized/lifeplan_cropped_images_tax/resnet/fold_0_best_acc_0.7365_epoch_46.pt \
--batch_size 16 \
--fold 0 \
--split test \
--crop_size 128 \
# --use_scale_aware \

############################ VIT-B16 MODELS ############################ 
python inference_single.py --data_name /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
--arch vit_b16 \
--model_path /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/models_vitb16/lifeplan_cropped_images_tax/vit_b16_bioscan_no_scale_aware/fold_0_best_acc_0.7643_epoch_45.pt \
--batch_size 16 \
--fold 0 \
--split test \
--crop_size 224 \
# --use_scale_aware \

python inference_single.py --data_name /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
--arch vit_b16 \
--model_path /home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/models_vitb16/lifeplan_cropped_images_tax/vit_b16_no_scale_aware/fold_0_best_acc_0.7605_epoch_24.pt \
--batch_size 16 \
--fold 0 \
--split test \
--crop_size 224 \
# --use_scale_aware \