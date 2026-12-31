<div align="center">

# Extensible Predictive Coding Classifiers

**Flexible, extensible brain-inspired networks that learn by predicting their input. Recurrent (rPCC) for speech, static (sPCC) for images.**

[![Paper: Neural Computation 2026](https://img.shields.io/badge/paper-Neural_Computation_2026-7c3aed)](https://doi.org/10.1162/NECO.a.1570)
![Python 3.8 to 3.11](https://img.shields.io/badge/Python-3.8–3.11-3776AB?logo=python&logoColor=white)
![NumPy, no autograd](https://img.shields.io/badge/NumPy-no_autograd-013243?logo=numpy&logoColor=white)
![Seeded and deterministic](https://img.shields.io/badge/runs-seeded_%26_deterministic-18bc9c)

### [Read the paper →](https://doi.org/10.1162/NECO.a.1570)

<img src="docs/readme/rpcc_schematic.svg" alt="One timestep of the two-layer recurrent model. Each layer predicts its own state from the previous timestep through V. Errors between layers, computed through U, correct that prediction. A label signal is used only in training." width="100%">

</div>

*One timestep of the two-layer rPCC. Each layer first **predicts** itself from the last timestep (orange), then **corrects** that prediction using the errors between layers (blue). The label (purple) only shapes learning. Symbols follow [MODEL_MATH.md](pypredcoding/MODEL_MATH.md).*

Extensible rebuild of models in [Rogers et al. (2026)](https://doi.org/10.1162/NECO.a.1570), which turned the predictive coding model of vision by [Rao & Ballard (1999)](https://doi.org/10.1038/4580) into classifiers of spoken words and images. The original code was hard-wired to its experiments. Here you can **compress, extend, reshape, and re-task** publication-equivalent models without touching model code.

## Features

**How prediction becomes recognition**

- **Predictive coding process: layers predict downward, and errors travel upward.** Each layer guesses the activity of the layer below through its weights `U`. Only what the guess missed, `e = r − U·r_above`, is used to revise the layers. Rao & Ballard proposed this to explain how visual cortex responds to context.
- **Time is predicted too (rPCC).** Speech unfolds, so each layer also forecasts its own next state through recurrent weights `V`, then corrects the forecast, cf. the Kalman filter. The miss, `e′`, is what trains `V`.
- **Learning is local.** Every weight changes by its own error times its own activity. The updates are hand-derived, with no backpropagation through the network.
- **rPCC only: words compete as they are heard.** You can plot how strongly the model favors the target word, words that start alike, and words that rhyme, [moment by moment](pypredcoding/results/plots/exp_260810_142715_plots/5000/avg-activations.diagnostics.mod.recurrent.exp_260810_142715.5000.pydb.png).
- **sPCC only: images are seen through receptive fields.** Inputs can be split into overlapping patches, as early visual cortex does. The model can then draw [what each layer believes it saw](pypredcoding/results/plots/exp_260811_105026_plots/500/receptive_fields/receptive-fields-image1.mod.static.exp_260811_105026.500.pydb.png).

**What you can change from a config**

| | Options |
|---|---|
| **Depth and width** | Any number of layers, any number of elements per layer |
| **Task** | `c1`: top units are class logits. `c2`: top units are anything/size and a new top-to-label map is learned. `None`: unsupervised |
| **Activation** | Linear or tanh |
| **Input** | rPCC: sequences, including uneven lengths. sPCC: tiled or whole, flat or 2D |
| **Priors** | Gaussian, sparse, uniform, or zero |
| **sPCC only: first layer receptive fields** | One flat layer, or one module per image patch |
| **sPCC only: training and inference modes** | Update states and weights together, settle for a set number of steps, or settle to equilibrium |


**Software details**

- **One config per experiment.** Configs are validated before training starts, with errors that say what to fix.
- **Reproducible.** Separate seeds control initialization and epoch shuffling, so a run can be repeated exactly.
- **Made for long runs.** Checkpoint, resume, or branch from another experiment. rPCC learning rates can follow a schedule.
- **Grid search built in.** Sweep any value, even one nested inside a schedule. A failed run is logged and the rest continue.
- **Diagnostics you can read.** Each run logs costs, accuracy, and [training KPIs](pypredcoding/TRAINING_KPIs.md) that flag instability, and can save plots.
- **Tested against the original.** Parity tests train the old and new code side by side and compare their weights. A [construction harness](pypredcoding/CONSTRUCTION_HARNESS.md) checks combinations of the options above.

**Published models, ready to run**

| Model | Task | Accuracy on the training set |
|---|---|---|
| rPCC | 12 CVCV words | [100% by about 2,000 epochs](pypredcoding/results/plots/exp_260810_142715_plots/5000/eval-accuracy-during-training.diagnostics.mod.recurrent.exp_260810_142715.5000.pydb.png) |
| sPCC | 5 natural images | [100% by about 350 epochs](pypredcoding/results/plots/exp_260811_105026_plots/500/eval-accuracy-during-training.diagnostics.mod.static.exp_260811_105026.500.pydb.png) |
| sPCC | 212 TRACE-like words | [about 80% by about 1,000 epochs](pypredcoding/results/plots/exp_260810_203406_plots/1000/eval-accuracy-during-training.diagnostics.mod.static.exp_260810_203406.1000.pydb.png) |

## Use them yourself

You need Python 3.8 to 3.11.

```bash
git clone https://github.com/brcodes/extensible_pcc.git
cd extensible_pcc
pip install -r requirements.txt
cd pypredcoding
python train_model.py --config config/config_rPCC_Rogers_2026_cvcv12_frozen_baseline.txt
```

That reproduces the 12-word model. All commands below also run from `pypredcoding/`. For the other two published models, swap in:

- `config_sPCC_Rogers_2026_raonaturalimages5_frozen_baseline.txt` (5 natural images)
- `config_sPCC_Rogers_2026_trace212_frozen_baseline.txt` (212 TRACE-like images/words)

**Build your own model:** edit `config/config_active.txt`. For example, these lines make a deeper rPCC with a learned readout:

```python
num_layers=3
hidden_lyr_sizes=[32, 16]
top_lyr_size=24               # free to differ from num_classes with c2
classif_method='c2'
kr={1:0.1, 2:0.1, 3:0.1}      # one learning rate per layer
kU={1:0.1, 2:0.1, 3:0.1, 'o':0.1}   # 'o' is the readout
kV={1:0.01, 2:0.01, 3:0.01}
ssqr={0:10, 1:10, 2:10, 3:5}  # error scaling, input included
ssqV={1:1, 2:1, 3:1}
```

**Make a pre-configured dataset:** run `python data.py --SETNAME`, or edit `data.py` to add a new set. `SETNAME` is one of:

- `cvcv12`, `trace212`, `raonaturalimages5` (Rogers et al. 2026)
- `tom3phon3let_16set`, `tom3phon3let_4set` (cochleograms of 3-letter CVC words)

**Run a grid search:** set your sweeps in `generate_grid_search_configs.py` (its docstring has examples), then:

```bash
python generate_grid_search_configs.py
python train_model.py --config config/configs_grid_search_YYMMDD_HHMMSS
```

**Check any re-wiring you do:**

```bash
python tests/test_model_construction.py                              # did you break anything? basic construction sweep
python tests/test_smoke_1input.py --model rPCC --task cvcv12         # did you break or misalign anything? one trn input, legacy code vs. new
python tests/test_equivalence_3epoch.py --model rPCC --task cvcv12   # did you break or misalign anything? three trn epochs, legacy code vs. new
```

The construction harness reflects the wiring as of August 2026.

**Read further:**

- [`MODEL_MATH.md`](pypredcoding/MODEL_MATH.md): detailed, comprehensive, human-audited equations
- [`CONFIG_README.md`](pypredcoding/CONFIG_README.md): the config API, with every parameter explained
- [`CONSTRUCTION_HARNESS.md`](pypredcoding/CONSTRUCTION_HARNESS.md): what the test harness covers
- [`REPRODUCE_ROGERS_ETAL_2026.md`](pypredcoding/documents/REPRODUCE_ROGERS_ETAL_2026.md): how the published results can be reproduced

## The original models

The repo holds two frameworks. `pypredcoding/` has extensible ("-ext") models and `validated_legacy_models/` has the inextensible ("-inext") ones; the latter is a close sibling of the repository submitted for Rogers et al. (2026), with original wiring, artifacts, and plots. Use it to reproduce most of the paper's key figures.

| From `validated_legacy_models/` | Run | Task |
|---|---|---|
| `cd recurrentPCC/` | `python rPCC_Trainer.py` | 12 CVCV words |
| `cd staticPCC/` | `python sPCC_Trainer5Nat.py` | 5 natural images |
| `cd staticPCC/` | `python sPCC_Trainer.py` | 212 TRACE-like words |

- **rPCC:** all main plots come from `ClassAcc_ExampInp_LexTimeCourse.py`, `LexPredParadigm_PhonClusterData.py`, and `RepSimAnalysis.py`. They also need one extra package: `pip install git+https://github.com/thelahunginjeet/kbutil.git`. For additional plots, such as phonological clustering, contact Rogers et al. 2026 corresponding author Kevin Brown.
- **sPCC:** training accuracy plots are generated automatically.

[`LEGACY_README.md`](validated_legacy_models/LEGACY_README.md) has the steps for each figure.

## Attribution

**The paper.** These models come from the following article. Please cite it if you use them in your work:

> Rogers, B., Li, M. Y.-C., Hannagan, T., Magnuson, J. S., & Brown, K. S. (2026). Extending a Formal Model of Predictive Coding to Human Spoken Word Recognition. *Neural Computation*, *38*(10), 1872–1911. https://doi.org/10.1162/NECO.a.1570

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{rogers2026extending,
  title   = {Extending a Formal Model of Predictive Coding to Human Spoken Word Recognition},
  author  = {Rogers, Bryce and Li, Monica Yi-Chen and Hannagan, Thomas and Magnuson, James S. and Brown, Kevin S.},
  journal = {Neural Computation},
  volume  = {38},
  number  = {10},
  pages   = {1872--1911},
  year    = {2026},
  doi     = {10.1162/NECO.a.1570}
}
```

</details>


<details>
<summary><b>File tree</b></summary>

```
root/
├── README.md
├── requirements.txt
│
├── docs/readme/... (README schematic and the script that draws it)
│
├── pypredcoding/
│ ├── CONFIG_README.md
│ ├── CONSTRUCTION_HARNESS.md
│ ├── TRAINING_KPIs.md
│ ├── MODEL_MATH.md
│ ├── cost_functions.py
│ ├── data.py
│ ├── generate_grid_search_configs.py
│ ├── model.py
│ ├── train_model.py
│ │
│ ├── config/
│ │ ├── config_active.txt
│ │ ├── config_rPCC_Rogers_2026_cvcv12_frozen_baseline.txt
│ │ ├── config_sPCC_Rogers_2026_raonaturalimages5_frozen_baseline.txt
│ │ └── config_sPCC_Rogers_2026_trace212_frozen_baseline.txt
│ │  
│ ├── data/
│ │ ├── Rogers_2026_cvcv12.pydb
│ │ ├── Rogers_2026_raonaturalimages5.pydb
│ │ ├── Rogers_2026_trace212.pydb
│ │ ├── tom_3phon3let_16set_nanpad.pydb
│ │ ├── tom_3phon3let_4set_nanpad.pydb
│ │ ├── metadata/...
│ │ └── raw/...
│ │ 
│ ├── documents/
│ │ ├── rpcc-cochleogram-experiment-docs-2026/...
│ │ ├── tiling-and-rfs-info/...
│ │ └── REPRODUCE_ROGERS_ETAL_2026.md
│ │ 
│ ├── log/... (populate by user)
│ ├── models/... (populate by user)
│ ├── results/... (populate by user)
│ ├── test_results/... (populate by user)
│ │
│ └── tests/
│   ├── parity_support.py
│   ├── test_equivalence_3epoch.py
│   ├── test_smoke_1input.py
│   └── test_model_construction.py
│
└── validated_legacy_models/
    ├── LEGACY_README.md
    ├── recurrentPCC/...
    └── staticPCC/...
```

</details>

**The code.** Monica Yin-Chen Li wrote the original "inextensible" codebase, and Bryce Rogers extended it using the equations of Kevin S. Brown. Portions were developed in connection with graduate research by B.R. at Oregon State University and by M.Y.-C.L. at the University of Connecticut. Additional, non-academic development by B.R. took place after 2025.

This statement describes the project's history and does not identify the copyright holder of the software, grant reuse rights, or imply endorsement by any institution named here. The article is © 2026 Massachusetts Institute of Technology.
