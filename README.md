# Distance-Modulated Mixture-of-Experts for Neural Signed Distance Fields

How quickly should a surface expert lose influence as a query moves away from its anchor? This Data Mining course project compares two distance functions in a neural signed distance field (SDF). Each model fits one mesh at a time. The tests cover **12 meshes, 48 fits and 16 fixed anchors per mixture**.

On the selected meshes, replacing the Gaussian factor with the rational factor reduced **overall MSE by 7.82%** and **near-surface MSE by 7.84%**. The two models share the same architecture, training schedule and initial scale.

[Check the tables](#check-the-tables) · [Run the experiment](#run-the-experiment) · [Mesh sources and credits](data/README.md) · [All 48 fits](results/by_seed.csv)

![Reference surfaces, distances for four fitted models, and the difference between rational and Gaussian distance maps](figures/comparison.png)

*Each row shows one shape from the study. The four central maps measure distance from the visible reference surface to each reconstructed mesh. In the final column, blue favors C2 and orange favors C1. The numbers below the maps are held-out near-surface SDF errors. They use different units from the colors.*

## Check the tables

Run these commands at the repository root with Python 3.11. The checks use only the standard library and need no downloads, GPU or training.

~~~sh
python scripts/verify.py
python -m unittest discover -s tests
~~~

The verifier divides each sum of squared errors in [errors.csv](results/errors.csv) by its query count. It selects the minimum-validation-loss step from [history.csv](results/history.csv) and checks the 192 per-fit metrics, all five LaTeX tables and the learned scales. To write fresh CSV and LaTeX files, supply a new output directory.

~~~sh
python scripts/verify.py --output build/reproduced
~~~

### Mean test MSE

All entries below are in units of 10⁻⁶. Lower is better. The CSV files retain the original scale.

| Model | Parameters | Overall | Uniform | Near surface | Inside |
|---|---:|---:|---:|---:|---:|
| A · Coordinate MLP | 50,177 | 8.3762 | 5.2136 | 9.9222 | 11.1075 |
| B · Content attention | 50,173 | 8.5380 | 5.2868 | 10.0411 | 11.8306 |
| C1 · Gaussian | 50,174 | 7.9860 | 4.8951 | 9.5081 | 10.7766 |
| C2 · Rational | 50,174 | **7.3611** | **4.5184** | **8.7623** | **9.9173** |

C2 lowered mean near-surface MSE relative to C1 in all four categories. Relative to A, the mean reduction was 11.69%. Omitting gears 48417 and 55559 and retaining equal category weights reduced this figure to 1.31%. A had the lowest near-surface mean for bowls. The categories were selected after examining a larger set of runs. The measurements describe held-out queries on these meshes with a single training seed.

| Report item | Files |
|---|---|
| Table 1 · Mean errors | [Results](results/macro.csv) · [LaTeX](results/tables/main.tex) |
| Table 2 · Ablations | [Relative reductions](results/comparisons.csv) · [LaTeX](results/tables/ablation.tex) |
| Table 3 · Categories | [Class means](results/by_class.csv) · [LaTeX](results/tables/categories.tex) |
| Table 4 · Individual meshes | [Per-object errors](results/by_object.csv) · [LaTeX](results/tables/per-shape.tex) |
| Table 5 · Sensitivity | [Gear omissions](results/sensitivity.csv) · [LaTeX](results/tables/sensitivity.tex) |
| Figures 1–4 | [Decay curves](figures/decay.tex) · [Surface errors](figures/comparison.png) · [All 60 views](figures/other-shapes.png) · [Gear errors](figures/gear-distances.png) |

## Method

A is a four-hidden-layer coordinate MLP. B blends the signed distances to 16 oriented tangent planes, with a shared neural residual. C1 and C2 multiply each unnormalized attention weight by a function of the Euclidean distance $d$ from the query to its anchor.

$$
h_{\mathrm{C1}}(d)=\exp(-\lambda d^2),\qquad
h_{\mathrm{C2}}(d)=\frac{1}{1+\lambda d^2},\qquad
\lambda=\log(1+e^{\beta}).
$$

Each mixture learns one scalar $\beta$, initialized at zero, and uses its softplus as the distance scale $\lambda$. The implementation adds the log of the factor to each attention score. C2 decays more slowly at a common scale. The [models](src/models.py) and [forward checks](scripts/check_models.py) show the two equivalent formulations.

**Evaluation.** Uniform selects the 8,192 box samples. Near selects every test query with absolute ground-truth SDF at most 0.02. Inside selects negative targets. These groups overlap. We average the per-object errors within each category and then average the four category means. Relative reduction is 100 times one minus the ratio of these means. The additional paired columns in the CSV average the individual percentage changes separately.

## Run the experiment

The following steps are optional. The report uses a fixed snapshot of the original fits. A new run writes to **work/** and leaves the published tables unchanged.

1. Use Python 3.11 in an isolated environment. Install the packages below. For a GPU run, use a CUDA-compatible build of PyTorch 2.8.0.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.check_models
python -m src.experiment plan
~~~

2. Follow the [data guide](data/README.md). The preparation step verifies input hashes, normalizes the mesh, samples the splits and checks anchor identity and the signs of 2,048 uniform test queries per mesh. This example uses a single helical shape.

~~~sh
python -m src.experiment prepare --object 55039
~~~

3. Run the four fits on that object, evaluate the selected checkpoints and render the zero sets. The **train** command runs 20,000 updates per fit. Use the same device for all methods on a shape.

~~~sh
python -m src.experiment train --object 55039 --device cpu
python -m src.experiment evaluate --object 55039
python -m src.experiment render --object 55039 --device cpu
~~~

4. To run all 48 fits, start with a separate work directory and all twelve inputs. The default device plan uses CPU for gear 462520 and bowl 11547e8d and CUDA for the other ten shapes. Add --device cpu to the training and rendering commands if required.

~~~sh
python -m src.experiment prepare --work work/full
python -m src.experiment train --work work/full
python -m src.experiment evaluate --work work/full
python scripts/verify.py --inputs work/full/evaluation --output build/new-run
python -m src.experiment render --work work/full
~~~

### Implementation details

- [Sampling](src/prepare.py) uses 65,536 training, 8,192 validation and 16,384 test queries per shape. Half come from a uniform box and half from the surface with Gaussian noise of standard deviation 0.015. Sampling and anchor seeds are 2026.
- [Training](src/train.py) uses seed 41, Adam, batches of 1,024 and a cosine schedule from 0.001 to 0.0001. Validation runs at step 1 and every 1,000 steps. [Evaluation](src/evaluate.py) uses the checkpoint with the lowest overall validation MSE.
- [Surface extraction](src/surfaces.py) starts from a 65³ grid, refines a narrow band on a 257³ grid and applies Marching Cubes. [Rendering](src/render.py) uses fixed cameras and computes C2 minus C1 at each visible reference point before clipping.
- Device arithmetic and mesh-library builds can change SDF estimates and subsequent fits. The verification command checks the archived statistics independently of those differences. It does not refit networks.

The repository contains code, aggregate error data, training histories and result figures. Original meshes, coordinate pools, model weights and the course report are distributed separately or retained by the author. See the [data guide](data/README.md) for access conditions and attribution.
