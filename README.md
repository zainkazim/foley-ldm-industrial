# Latent diffusion for industrial machine sounds

This is a TU Ilmenau master's project (Media Technology, 2025), supervised by Fraunhofer IDMT.
It adapts the best-performing system of [DCASE2023 Task 7 (Foley sound synthesis)](https://dcase.community/challenge2023/task-foley-sound-synthesis) to generate industrial machine sounds.

The base system and most of the code in `src/` and `taming/` come from the original repository by Yuan et al. (University of Surrey).
The untouched original code is on the branch `original-code`. The rest of this README describes what this project added. The original README follows below.

## At a glance

```mermaid
flowchart LR
  D[Machine sounds] --> L[build_metadata.py]
  L --> A[train_ae.py]
  A --> S[compute_scale_factor.py]
  S --> T[train_ldm.py]
  T --> G[generate.py]
  P[Class prompt] --> G
  G --> O[New machine sounds]
  O --> E[evaluate.py]
```

Run the scripts in this order. Exact commands: [How to run](#how-to-run).

## What the project did
1. **Reproduced the original system** from its released checkpoints, to check that the pipeline works as the paper describes.
2. **Retrained it from scratch on the DCASE2023 Foley development set.** The variational autoencoder and the latent diffusion U-Net were retrained; the CLAP text encoder and the HiFi-GAN vocoder stayed pretrained.
3. **Retrained it on industrial sounds:** the DCASE2020 Task 2 development set, covering fan, pump, slider, valve, ToyCar and ToyConveyor. Text prompts such as "sound of toy conveyor" condition the generation.
4. **Evaluated the synthetic audio** with class-wise Fréchet Audio Distance, mel-spectrogram MSE and PCA of feature embeddings. A further test trained a ResNet classifier on real data alone and on real plus synthetic data.

## What the team presented (December 2025)
The full account is in the project report: *Investigating Best-Performing Models for Foley Sound Synthesis in DCASE2023 Task 7*, Master's Project, TU Ilmenau, submitted on 15 December 2025. The dataset and results below come from it.

**Dataset:** the [DCASE2020 Task 2](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds) development set, normal machine sounds.

| Machine | ToyCar | Valve | Fan | Pump | ToyConveyor | Slider |
|---|---|---|---|---|---|---|
| Clips | 4,000 | 3,921 | 3,675 | 3,349 | 3,000 | 2,804 |

**Results:**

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

## Continued after the presentation (December 2026)
The project was finished, but the idea was worth taking further: a sound model for machines that anyone can train and run on their own computer. Zain Ali continued it from the team's later version, which uses the DCASE2023 Task 2 machines: bearing, fan, gearbox, slider, ToyCar, ToyTrain and valve, with 1,000 training clips each.

| Improved | Effect | How it was checked |
|---|---|---|
| The trained autoencoder is loaded into the diffusion model | The model learns from real sound patterns | Rebuilds unseen recordings with a signal-to-noise ratio of 13.4 dB |
| The trained CLAP text encoder is loaded from the released file | The model can tell the machine names apart | Similarity of "fan" and "valve": 0.999 before, 0.48 now |
| Spectrograms become sound with Griffin-Lim | Clear sound instead of noise | Spectrogram error on real recordings about 0.2, against 1.3 to 2.3 with the released vocoder |
| The scale factor was measured again | The diffusion model gets values in the range it expects | 0.264 instead of 0.182 |
| Mixed precision and data loading | Trains on Windows with an 8 GB graphics card | A full training run |
| A missing or wrong model file stops the run | Mistakes show at once | Automatic tests |
| Evaluation script, full package list and instructions | Others can repeat the work | Every script was run. The autoencoder training only briefly, because the team's trained one was used |

**Result:** the sound model was trained again from zero for 10,000 steps, about 80 minutes on an RTX 4060 laptop, and made 12 new sounds per machine. The autoencoder is the one the team trained.

A classifier that has heard only real recordings was asked which machine it hears:

| Tested on | Right machine |
|---|---|
| Real recordings it had not heard | 91% |
| **Generated sounds** | **77%** |
| Guessing | 14% |

| Gearbox | Fan | Bearing | ToyTrain | ToyCar | Valve | Slider |
|---|---|---|---|---|---|---|
| 100% | 97% | 94% | 94% | 67% | 56% | 33% |

![Real recordings above, generated sounds below](results/real-and-generated.png)

One generated sound per machine is in [`examples/`](examples), the first of each and not the best. The measured values are in [`results/`](results).

**What this shows:** the model makes sounds that belong to the requested machine, most clearly for gearbox, fan and bearing. Slider and valve are the weakest, and with only 12 sounds per machine their values are rough: a second classifier gave the same 77% overall, but 83% for slider and 31% for valve. Adding the new sounds to the training data did not improve the classifier (89% instead of 91%).

**Next:** longer training, more sounds per machine, and a listening test with people.

### Did the changes make it better?
**Yes for making the requested machine. Not for improving a classifier.**

**1. The same test for the model before and after the changes.** The earlier model is the team's from October 2025, trained for 15,000 steps on the same recordings and run with the original code. The new one was trained for 10,000 steps. Both were judged by the same classifier, trained only on real recordings.

| Recognised as the right machine | Before | After | Real recordings |
|---|---|---|---|
| ToyCar | 0% | **67%** | 100% |
| ToyTrain | 33% | **94%** | 100% |
| Both | 17% | **81%** | 100% |

Each classifier run heard one and the same machine in all 24 earlier sounds, whichever name was asked for. The new model follows the name. This covers two of the seven machines, with 12 sounds each. The numbers are in [`results/before-and-after.csv`](results/before-and-after.csv).

**2. Compared with the presented results.** The presented results come from another dataset and an earlier training, so only the change within each row says something.

| Test | Presented | Now | Better? |
|---|---|---|---|
| Classifier trained on real sounds | 97.7% | 91.4% | Not comparable: 13,941 training clips then, 1,050 now |
| Change when generated sounds are added | -0.5 points | -2.4 points | No. Neither version helped the classifier. 2.4 points are 5 of 210 clips |
| FAD | 8.8 to 15.3 | Not measured | Unknown. It needs the same machines and many more sounds |
| Generated sounds recognised as the right machine | Not measured | 77% | New test |

The faults described above were found in the code and model of October 2025. They say nothing about the presented results.

## Files added or changed
| File | Purpose |
|---|---|
| `build_metadata.py` | Builds the train/test JSON lists and the class index from a `DatasetIndus/{train_data,test_data}/<class>/` folder |
| `preprocessing.ipynb` | Data preparation and inspection |
| `train_ae.py`, `test_ae.py` | Train and test the variational autoencoder on mel-spectrograms (PyTorch Lightning) |
| `compute_scale_factor.py` | Computes the latent scale factor from a trained autoencoder |
| `train_ldm.py` | Trains the latent diffusion U-Net, conditioned on CLAP text embeddings |
| `configs/dcase7_finetune.yaml` | Configuration for retraining |
| `evaluate.py` | Compares real and synthetic clips per class: Fréchet distance, spectrogram MSE, PCA, and a small ResNet trained with and without synthetic clips. Added in December 2026, after the report |
| `generate.py` | Rewritten for class-conditioned generation from the retrained models. Turns the spectrogram into sound with Griffin-Lim |
| `checkpoints.py` | Loads the trained autoencoder into the diffusion model. Added in December 2026 |
| `src/clap/...`, `src/latent_diffusion/.../modules.py` | Small compatibility fixes |
| `requirements-retraining.txt` | Environment used for retraining |

## How to run
You need Python 3.9 and an NVIDIA graphics card with 8 GB. This was checked on Windows with an RTX 4060.

1. Install the packages in the order given at the top of `requirements-retraining.txt`.
2. Put `clap_submit.ckpt` from the [original release](https://zenodo.org/record/7916585) in this folder.
3. Download the RoBERTa text encoder: `huggingface-cli download roberta-base --local-dir hf_cache/roberta-base`
4. Put the sounds in `DatasetIndus/train_data/<class>/*.wav` and `DatasetIndus/test_data/<class>/*.wav`.
5. Run the scripts in this order:

```
python build_metadata.py
python train_ae.py  --config configs/dcase7_finetune.yaml
python compute_scale_factor.py --config configs/dcase7_finetune.yaml --ckpt model_logs/ae_dcase7_v1/checkpoints/last.ckpt
# copy the printed scale factor into configs/dcase7_finetune.yaml
python train_ldm.py --config configs/dcase7_finetune.yaml --max_steps 10000
python generate.py  --config configs/dcase7_finetune.yaml --per_class 100
python evaluate.py  --real DatasetIndus/test_data --train DatasetIndus/train_data --synthetic model_logs/results/generations
```
On Linux, `NUM_WORKERS` sets the number of loading processes.

**About `evaluate.py`:** the team's original evaluation code isn't in this repository, and the presented results don't come from this script. The new results do. It repeats the four measurements and adds the recognition test, but its Fréchet distance uses log-mel statistics instead of a pretrained audio model, so compare its numbers only with each other. `python -m unittest discover tests` checks it on made-up sounds.

Datasets and checkpoints aren't included. The DCASE datasets are at [dcase.community](https://dcase.community).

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
