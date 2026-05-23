# UCM-GTK: Weakly Supervised Urban Change Monitoring via Generative Training and the Knowledge of Typical Geographic Features Fusion

![UCM-GTK Framework](fig1.png)

## Environment

The experiments were conducted on a Dell Workstation with NVIDIA Quadro P5000 GPU and Windows 10.

**Crucial packages:**
- Python 3.11.11
- CUDA 12.1
- PyTorch 2.1.0 + torchvision 0.16.0
- numpy 1.24.4
- pillow 9.5.0
- matplotlib 3.10.0
- scikit-learn 1.2.0
- opencv-python 4.7.0
- cuDNN 8.8.1

## Data Acquisition

- SECOND dataset: [https://opendatalab.org.cn/OpenDataLab/SECOND]
- WHU-GCD dataset: [https://gpcv.whu.edu.cn/data/WHU Generative Change Detection Dataset.html]

## Data Preparation

Place the datasets in the following structure:
```
datasets/
├──SECOND/
│ ├── train/
│ │ ├── t1/      # T1 images
│ │ ├── t2/      # T2 images
│ │ └── label/   # Change masks
│ ├── val/
│ └── test/
└── WHU-GCD/
└── ...
```

## Train
```bash
# Train on SECOND dataset with 100% labeled data
python training/train.py --dataset SECOND --labeled_ratio 1.0 --seed 42

# Train on SECOND dataset with 10% labeled data
python training/train.py --dataset SECOND --labeled_ratio 0.1 --seed 42
```
The configs can be modified in config.yaml.

## Test
```
python evaluation/evaluate.py --dataset SECOND --checkpoint checkpoints/model.pth
```
The configs can be modified in config.yaml.

## Change Detection Network
- Generator: U-Net++ with nested skip connections 
- Discriminator: VGG-based with auxiliary classifier 

## Random Seeds
42, 123, 456, 789, 1024 (5 runs)

## Contact
polaris_bw@163.com