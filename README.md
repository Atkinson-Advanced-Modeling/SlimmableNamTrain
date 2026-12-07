# Slimmable NAM Training

This repository contains the training code for the [Slimmable NAM paper](https://arxiv.org/abs/2511.07470). The paper used a research-only `SlimmableWaveNet` architecture identifier. Official Gateway releases do not support that identifier.

To train a new slimmable model, use the [upstream WaveNet training configuration](https://github.com/sdatkinson/neural-amp-modeler/blob/main/nam_full_configs/models/wavenet_slimmable.json) with `nam-full`. The exported model uses the `WaveNet` architecture and records slimming in its layer configuration. See the [example model in NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/example_models/slimmable_wavenet.nam).

## Installation
This is an [extension](https://github.com/sdatkinson/neural-amp-modeler/pull/441) for [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler).
To use it,
1. Clone this repo and and install the package (i.e. `pip install .`).
2. Place `extension_slimmable.py` in your extensions folder.

This will enable you to use the `SlimmableWaveNet` model architecture when training using `nam-full`.

## Data
To replicate results from the paper, download data from [Google Drive](https://drive.google.com/drive/folders/1XFx1XLU0x-f84B16uMqXuzDiBrLtiqav?usp=drive_link) to `inputs/data/`.

## Training a model
Use the `nam-full` entry point from [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler).
Examples of configuration files for the new architecture are available in the `inputs/models/` directory.

Then, run `nam-full` as usual from the command line, e.g.
```bash
nam-full \
inputs/configs/data/clean.json \
inputs/configs/models/a2/slimmable.json \
inputs/configs/learning.json \
outputs/clean
```
Note that relative paths are used in the data configurations, so you should run from the directory containing this README.
