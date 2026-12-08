# Music Genre Classifier: 1D CNN on Raw Audio

A PyTorch convolutional neural network that classifies music into **12 genres** directly from the **raw audio waveform**, without spectrograms or hand-crafted audio features. The project started as a 6-genre prototype and was scaled up to 12 genres.

Beyond classification, the model's internal embeddings are analysed with UMAP to see how it organises music. The goal is to use these embeddings for audio-based similarity search and recommendations.

## Results (12 genres)

| Metric | Value |
|---|---|
| Validation accuracy | **~56%** (55.3% at the final epoch, 57.4% best) |
| Macro precision | 57.7% |
| Macro recall | 55.2% |
| Random-chance baseline | 8.3% |

Per-genre recall (the share of each genre classified correctly):

| Strong | Medium | Weak |
|---|---|---|
| hip hop 83% | reggae 70% | electronic 45% |
| classical 81% | jazz 63% | rock 41% |
| | country 57% | folk 36% |
| | heavy metal 55% | indie rock 26% |
| | soul 55% | |
| | latin 51% | |

### Why ~56%?
Most errors come from genres that genuinely sound alike, not from random mistakes:

- **Indie rock vs rock is the biggest confusion.** Indie rock is predicted as rock more often than as indie rock (64 vs 56 clips). The two are extremely similar acoustically; the difference is often about culture rather than sound.
- **Rock acts as a "catch-all" for guitar-based music:** country, heavy metal and folk are often predicted as rock.
- **Groove-based genres overlap:** electronic, soul and latin are often predicted as hip hop.
- **Jazz and classical** are sometimes confused, since both are acoustic and have no drum machines.

The most distinctive genres sound the least like the others: hip hop (heavy beats and vocals) and classical (orchestral, no drums).

### Training curves
- Train and validation accuracy stay close together (54% vs 55% at epoch 40), so the model is **not overfitting**.
- Training loss was still falling at epoch 40, so more epochs would probably bring a small further gain.

## What the model learned (UMAP)

Validation clips were embedded with the trained model and projected to 2D with UMAP, comparing two layers:

| Layer | What it shows |
|---|---|
| Flattened convolutional features (32,768-d) | One mixed blob. These features are ordered by time, so the same sound at a different moment looks different. |
| Penultimate layer (512-d) | Clear genre clusters. The classifier head has already turned the timeline into a summary of the whole clip. |

In the penultimate-layer embedding, the model groups genres along musically meaningful lines, **even though nothing in training says that any two genres are related**:
- **Acoustic:** classical, jazz, folk
- **Guitar:** heavy metal, rock, indie rock, country
- **Groove and beat:** hip hop, latin, electronic, reggae

The same broad layout appears in both the 6-genre and 12-genre models.

## Data

- **16,191 audio clips** across 12 genres: electronic, indie rock, rock, latin, jazz, reggae, classical, heavy metal, folk, soul, hip hop and country.
- Classes are imbalanced, from 909 clips (heavy metal) to 1,722 (rock).
- Each clip is a pickle of `(audio, genre, track_id)`. The audio is a `udls` `AudioExample` holding 16-bit PCM samples.
- A precomputed `genre_index.pkl` (genre → file names) allows any subset of genres to be selected without scanning every file.

The dataset, checkpoints and TensorBoard logs are not included in this repository.

## Model

**Input:** a mono waveform crop of 262,144 samples (2¹⁸), scaled to [-1, 1].

**Feature extractor:** 6 blocks of `Conv1d(kernel 7) → BatchNorm → ReLU → MaxPool(4)`
- Channels: 1 → 16 → 32 → 64 → 128 → 256 → 512
- Each block shrinks the time dimension 4×, so 262,144 samples become **64 time steps × 512 features**.

**Classifier head:** flatten (32,768) → `Linear 2048` → `Linear 512` → `Linear 12`, with BatchNorm, ReLU and Dropout(0.5) on the hidden layers.

About 68M parameters, almost all of them in the first linear layer.

## Training

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | Adam, learning rate 1e-4 |
| Batch size | 32 |
| Epochs | 40 |
| Split | 80/20 random train/validation |
| Augmentation | Random crop (train), center crop (validation) |
| Hardware | CUDA GPU, about 4.5 hours for 40 epochs |

Tracked in TensorBoard: train and validation loss, train and validation accuracy, and macro precision and recall.

## Future work

- **Top-3 accuracy:** in future testing, measure whether the correct genre is among the model's **top 3 predictions**. With closely related genres like indie rock and rock, top-1 accuracy undersells the model; top-3 better reflects whether it has placed a clip in the right musical neighbourhood, which is also what matters for recommendations.
- **Test-time multi-crop:** validation currently hears only about 3% of each clip (one center crop). Averaging predictions over several crops should improve accuracy without retraining.
- **Global average pooling** instead of flattening, to make features independent of when a sound occurs and to cut the parameter count sharply.
- **Similarity search** on the embeddings (cosine nearest neighbours) for "sounds like this" recommendations.
- **Split by track ID** and add a held-out test set, so that the validation score is fully independent.
- **Baselines:** a mel-spectrogram CNN and a pretrained audio model, for comparison.
- **Training:** a learning-rate scheduler, more epochs, and class-weighted loss for the imbalanced genres.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchaudio numpy scikit-learn umap-learn matplotlib seaborn tensorboard udls
```

Open `model.ipynb`, update the data paths, and run the cells in order. To view the training curves:

```bash
tensorboard --logdir=runs
```
