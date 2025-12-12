#!/bin/bash

CODENAME=booster_gym
USER_NAME=$4
cp /staging/${USER_NAME}/${CODENAME}.tar.gz .
tar -xzf ${CODENAME}.tar.gz
rm ${CODENAME}.tar.gz
cd ${CODENAME}

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
mkdir miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-py310_24.5.0-0-Linux-x86_64.sh -O miniconda3/miniconda.sh
bash miniconda3/miniconda.sh -b -u -p miniconda3

source miniconda3/bin/activate
conda create -y -n py38env python=3.8
conda activate py38env
find $CONDA_PREFIX -name "libpython3.8.so.1.0"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

conda create --name booster_gym python=3.8
conda activate booster_gym

conda install numpy=1.21.6 pytorch=2.0 pytorch-cuda=11.8 -c pytorch -c nvidia

cp /staging/whuang369/IsaacGym_Preview_4_Package.tar.gz .
tar -zxvf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python
pip install -e .
cd ../..

pip install -r requirements.txt

wandb login d0dbec0b8f79cdb57ef36ae46bb16a336954b2ca

pid=$1  # ranges from 0 to num_commands*num_jobs-1
step=$2 # ranges from 0 to num_jobs-1
cmd=`tr '*' ' ' <<< $3` # replace * with space
cmd="${cmd} "
echo $cmd

wandb online
$cmd