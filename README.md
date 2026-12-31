# Latent diffusion for industrial machine sounds

An AI model that makes the sound of a named machine: fan, valve, gearbox and more. Listen to the [examples](examples).

A master's project at TU Ilmenau (2025), supervised by Fraunhofer IDMT, and continued in December 2026. It builds on the best system of [DCASE2023 Task 7](https://dcase.community/challenge2023/task-foley-sound-synthesis) by Yuan et al. Their untouched code and README are on the branch [`original-code`](../../tree/original-code).

```mermaid
flowchart LR
  P[Machine name] --> C[Text encoder: CLAP]
  C --> D[Diffusion model]
  D --> A[Autoencoder: spectrogram]
  A --> G[Griffin-Lim: sound]
```

## Did it get better? Yes

The same tests for the team's model of October 2025 and the new one, on the two machines both have:

| | Before | After | Real recordings |
|---|---|---|---|
| **FAD**, ToyCar (lower is better) | 23.4 | **10.9** | 0.9 |
| **FAD**, ToyTrain | 20.1 | **7.5** | 0.8 |
| **Recognised as the right machine** | 17% | **81%** | 100% |

- **FAD** (Fréchet Audio Distance, VGGish) says how close the sounds are to real recordings.
- **Recognised** comes from a classifier that has heard only real recordings and has to name the machine.

12 sounds per machine and version. The new model was trained for 10,000 steps, the earlier one for 15,000.

## All seven machines

| | Valve | Fan | ToyTrain | Bearing | ToyCar | Slider | Gearbox | Mean |
|---|---|---|---|---|---|---|---|---|
| FAD, 100 sounds each | 6.1 | 7.0 | 7.4 | 9.0 | 10.3 | 11.3 | 11.4 | **8.9** |
| Recognised, 12 sounds each | 56% | 97% | 94% | 94% | 67% | 33% | 100% | **77%** |

![Real recordings above, generated sounds below](results/real-and-generated.png)

**What is still missing**
- Real recordings reach a FAD of 0.1 to 0.4 against each other, so a difference can still be measured.
- By FAD, six of the seven machines are closer to another real machine than to their own. The generated sounds share a common colour.
- Slider and valve are rough values: a second classifier gave 83% and 31%, with the same mean of 77%.
- Adding them to the training data did not improve a classifier (89% instead of 91%).

**Next:** train longer, and turn spectrograms into sound with a trained vocoder instead of Griffin-Lim.

<details><summary><b>What was fixed in December 2026</b></summary>

| Improved | Effect | How it was checked |
|---|---|---|
| The trained autoencoder is loaded into the diffusion model | The model learns from real sound patterns | Rebuilds unseen recordings with a signal-to-noise ratio of 13.4 dB |
| The trained CLAP text encoder is loaded from the released file | The model can tell the machine names apart | Similarity of "fan" and "valve": 0.999 before, 0.48 now |
| Spectrograms become sound with Griffin-Lim | Clear sound instead of noise | Spectrogram error on real recordings about 0.2, against 1.3 to 2.3 with the released vocoder |
| The scale factor was measured again | The diffusion model gets values in the range it expects | 0.264 instead of 0.182 |
| Mixed precision and data loading | Trains on Windows with an 8 GB graphics card | A full training run |
| A missing or wrong model file stops the run | Mistakes show at once | Automatic tests |
| Evaluation script, full package list and instructions | Others can repeat the work | Every script was run. The autoencoder training only briefly, because the team's trained one was used |

</details>

<details><summary><b>What the team presented in December 2025</b></summary>

The report is *Investigating Best-Performing Models for Foley Sound Synthesis in DCASE2023 Task 7*, TU Ilmenau, 15 December 2025. The team rebuilt the original system, retrained it on the Foley data and then on the machine sounds of DCASE2020 Task 2 (20,749 clips).

| | Valve | Slider | Fan | ToyCar | ToyConveyor | Pump |
|---|---|---|---|---|---|---|
| FAD | 8.83 | 9.60 | 13.79 | 13.86 | 15.23 | 15.32 |

A classifier reached 97.7% with real sounds, and 97.2% with generated sounds added.

These values come from other machines, other data and another setup, so they cannot be compared with the ones above. The faults fixed later were found in the model of October 2025 and say nothing about these results.

</details>

<details><summary><b>How to run it</b></summary>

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
python fad.py       --real DatasetIndus/train_data --synthetic model_logs/results/generations
```
On Linux, `NUM_WORKERS` sets the number of loading processes.

`evaluate.py` also gives a Fréchet distance, but from spectrograms. For FAD use `fad.py`. Tests: `python -m unittest discover tests`. All values are in [`results/`](results). Datasets and checkpoints are not included.

</details>

<details><summary><b>Files</b></summary>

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
| `fad.py` | Fréchet Audio Distance with VGGish. Added in December 2026 |
| `checkpoints.py` | Loads the trained autoencoder into the diffusion model. Added in December 2026 |
| `src/clap/...`, `src/latent_diffusion/.../modules.py` | Small compatibility fixes |
| `requirements-retraining.txt` | Environment used for retraining |

</details>

## Team and credits
- **Team:** Muhammad Afaq Khattak, Zain Ali, Syed Mir Izhar Ali Shah
- **Supervisors:** Dr. Andrew McLeod and Saichand Gourishetti (Fraunhofer IDMT); responsible professor: Prof. Dr.-Ing. Stephan Werner (TU Ilmenau)
- **Base system:** Y. Yuan, H. Liu, X. Liu, X. Kang, M. D. Plumbley, W. Wang, "Latent Diffusion Model Based Foley Sound Generation System for DCASE Challenge 2023 Task 7", [arXiv:2305.15905](https://arxiv.org/abs/2305.15905)
