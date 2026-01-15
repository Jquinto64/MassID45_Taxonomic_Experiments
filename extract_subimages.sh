#!/bin/bash
#SBATCH --gres=gpu:l40s:1   # request GPU(s)
#SBATCH --cpus-per-task=16   # number of CPU cores
#SBATCH --mem=12G           # memory per node
#SBATCH --array=0           # array value (for running multiple seeds, etc)
#SBATCH --time=4:00:00
#SBATCH --output=slogs/%x_%A-%a_%n-%t.out
                            # %x=job-name, %A=job ID, %a=array value, %n=node rank, %t=task rank, %N=hostname
                            # Note: You must manually create output directory "slogs" 
#SBATCH --open-mode=append  # Use append mode otherwise preemption resets the checkpoint file
#SBATCH --job-name=lifeplan_subimage_extraction_mp_swinir_bioscan_tax
#SBATCH --exclude=kn020,kn019

ENV_NAME=md5
module load StdEnv/2020 
module load python/3.10.2
# module load cuda/11.8.0
module load opencv/4.8.0
source /home/jquinto/projects/aip-gwtaylor/jquinto/virtualenvs/$ENV_NAME/bin/activate

# Debugging outputs
pwd
python --version
pip freeze

python extract_subimages.py --coco-root /home/jquinto/projects/aip-gwtaylor/jquinto/h/lifeplan_b_v9_cropped_center \
--output-dir /home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax \
--padding 0.05 \
--resize-mode none \
--num-workers 16