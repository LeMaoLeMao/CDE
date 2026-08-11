# Concept-Driven Exploration for RL

Official code for **[CDE: Concept-Driven Exploration for Reinforcement Learning](https://sites.google.com/view/concept-learn/home)** (IROS 2026) 

## 1. Dependencies
```
sudo apt update
sudo apt install libosmesa6-dev libgl1-mesa-glx libglfw3
```

```
cd CDE
conda env create -f environment.yml

conda activate CDE

cd robosuite
pip install -e .
```

## 2. Quickstart

Train agent on Franka-kitchen microwave task.
```
python train.py task=kitchen_microwave
```

Train agent on Robosuite lift task.
```
python train.py task=robosuite_lift
```

Results will be stored under [exp_local](./exp_local) dir.

## 3. Acknowlegement
This code is partly based on [DrQ-v2](https://github.com/facebookresearch/drqv2), [sear-rl](https://github.com/sear-rl/sear-rl), and [plan-seq-learn](https://github.com/mihdalal/planseqlearn).
We thank the authors for releasing their code.

## 4. Citation
If you find this repo useful, pleas cite:
```
@article{mao2025cde,
  title={CDE: Concept-Driven Exploration for Reinforcement Learning},
  author={Mao, Le and Liu, Andrew H and Zabounidis, Renos and Niu, Yanan and Kingston, Zachary and Campbell, Joseph},
  journal={arXiv preprint arXiv:2510.08851},
  year={2025}
}
```