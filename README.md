# Latent diffusion for industrial machine sounds

**Branch `industrial-retraining`.** This is a TU Ilmenau master's project (Media Technology, 2025), supervised by Fraunhofer IDMT.
It adapts the best-performing system of [DCASE2023 Task 7 (Foley sound synthesis)](https://dcase.community/challenge2023/task-foley-sound-synthesis) to generate industrial machine sounds.

The base system and most of the code in `src/` and `taming/` come from the original repository by Yuan et al. (University of Surrey).
The rest of this README describes what this project added. The original README follows below.

## What the project did
1. **Reproduced the original system** from its released checkpoints, to check that the pipeline works as the paper describes.
2. **Retrained it from scratch on the DCASE2023 Foley development set.** The variational autoencoder and the latent diffusion U-Net were retrained; the CLAP text encoder and the HiFi-GAN vocoder stayed pretrained.
3. **Retrained it on industrial sounds:** the DCASE2020 Task 2 development set, covering fan, pump, slider, valve, ToyCar and ToyConveyor. Text prompts such as "sound of toy conveyor" condition the generation.
4. **Evaluated the synthetic audio** with class-wise Fréchet Audio Distance, mel-spectrogram MSE and PCA of feature embeddings. A further test trained a ResNet classifier on real data alone and on real plus synthetic data.

## Results (DCASE2020 Task 2, from the project report)
These numbers are copied from the team's final report. The scripts here are the team's later HPC version; the run on the cluster used a different set of machine classes, so rerunning them won't reproduce this table exactly.
| Class | FAD (lower is better) |
|---|---|
| Valve | 8.83 |
| Slider | 9.60 |
| Fan | 13.79 |
| ToyCar | 13.86 |
| ToyConveyor | 15.23 |
| Pump | 15.32 |

- On a held-out set of real recordings, the classifier reached **97.7%** accuracy when trained on real data alone, and **97.2%** when trained on real plus synthetic data.
- So the synthetic clips are consistent with their classes and compatible with real data, but they didn't improve a classifier that was already near its ceiling.
- The PCA plots show that real and synthetic clips form overlapping clusters for each class.

## Files added or changed on this branch
| File | Purpose |
|---|---|
| `build_metadata.py` | Builds the train/test JSON lists and the class index from a `DatasetIndus/{train_data,test_data}/<class>/` folder |
| `preprocessing.ipynb` | Data preparation and inspection |
| `train_ae.py`, `test_ae.py` | Train and test the variational autoencoder on mel-spectrograms (PyTorch Lightning) |
| `compute_scale_factor.py` | Computes the latent scale factor from a trained autoencoder |
| `train_ldm.py` | Trains the latent diffusion U-Net, conditioned on CLAP text embeddings |
| `configs/dcase7_finetune.yaml` | Configuration for retraining |
| `generate.py` | Rewritten for class-conditioned generation from the retrained models |
| `src/clap/...`, `src/latent_diffusion/.../modules.py` | Small compatibility fixes |
| `requirements-retraining.txt` | Environment used for retraining |

## How to run
```
python build_metadata.py                                    # expects DatasetIndus/train_data/<class>/*.wav and test_data/
python train_ae.py  --config configs/dcase7_finetune.yaml
python compute_scale_factor.py --config configs/dcase7_finetune.yaml --ckpt model_logs/ae_dcase7_v1/checkpoints/last.ckpt
python train_ldm.py --config configs/dcase7_finetune.yaml
python generate.py
```
Datasets and checkpoints aren't included. Download the DCASE datasets from [dcase.community](https://dcase.community), and the pretrained CLAP and original checkpoints from the [original release](https://zenodo.org/record/7916585).

## Team and credits
- **Team:** Muhammad Afaq Khattak, Zain Ali, Syed Mir Izhar Ali Shah
- **Supervisors:** Dr. Andrew McLeod and Saichand Gourishetti (Fraunhofer IDMT); responsible professor: Prof. Dr.-Ing. Stephan Werner (TU Ilmenau)
- **Base system:** Y. Yuan, H. Liu, X. Liu, X. Kang, M. D. Plumbley, W. Wang, "Latent Diffusion Model Based Foley Sound Generation System for DCASE Challenge 2023 Task 7", [arXiv:2305.15905](https://arxiv.org/abs/2305.15905)

---

# Original README

# Dcase2023_task7
This is the code for Dcase 2023 Challenge task 7 

For more details of this task please go to [Dcase official website](https://dcase.community/challenge2023/task-foley-sound-synthesis)


## Pretrained checkpoint

Two models are used for this system. 
You can find checkpoints for this task [here](https://zenodo.org/record/7916585)

## Example

The implementation of the task on [Google Colab](https://colab.research.google.com/drive/1bgs2P5MlP5XCM5Pc70TCYnRKmkXnbpBp?usp=sharing)

## Citations ##
If you find this code useful in your research, please cite our work:
```bib
@article{yuan2023latent,
  title={Latent Diffusion Model Based Foley Sound Generation System For DCASE Challenge 2023 Task 7},
  author={Yuan, Yi and Liu, Haohe and Liu, Xubo and Kang, Xiyuan and Plumbley, Mark D and Wang, Wenwu},
  journal={arXiv preprint arXiv:2305.15905},
  year={2023}
}
```
