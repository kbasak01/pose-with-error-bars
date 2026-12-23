# pose-with-error-bars

This repository adds conformal pose sets to a frozen spacecraft pose pipeline,
[spacecraft-pose-baseline](https://github.com/kbasak01/spacecraft-pose-baseline). For each image, the system returns a
rotation ball and a translation ball around the estimated pose, or it abstains. The sets are calibrated on synthetic
[SPEED+](https://purl.stanford.edu/wv398fc4383) images for 90% coverage, and they reach 89.4% on synthetic test images.
On the hardware-in-the-loop (HIL) `lightbox` images, the same sets cover 66.0%. The coverage guarantee needs calibration
and test images from the same distribution, and this repository measures how much is lost when that fails.

![One pose set on synthetic, lightbox and sunlamp images](assets/domain_tour.gif)

*Pose sets with the A1 score (a rotation ball and a translation ball) at α = 0.10, which means 90% nominal coverage, all
with the quantile from synthetic images. Blue: the estimate and 24 poses on the set boundary. Orange, dashed: the true
pose. The frames are a seeded choice of 6 per domain with every outcome shown, so rare outcomes are over-represented.
The bars count all frames. SPEED+ imagery, CC BY-NC-SA 4.0.*

## Results

One quantile at α = 0.10, computed on 4,798 synthetic calibration frames, is applied to every domain.
Perspective-n-Point (PnP) finds no pose on some frames, and there are two ways to count them:

- `abstain_allowed`: a frame without a pose is an abstention and counts as covered. Coverage is the probability that the
  system abstains or returns a set with the true pose.
- `answer_required`: a frame without a pose is a miss.

A silent failure is a frame where the system returns a set and the true pose is outside it. Brackets give 95%
Clopper-Pearson intervals. The table uses the A1 score.

| Domain | Frames | Convention | Coverage | Answer rate | Silent failures | Coverage if answered |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| synthetic | 4,797 | `abstain_allowed` | 0.8941 [0.8850, 0.9027] | 0.928 | 0.106 | 0.886 |
| `lightbox` | 3,370 | `abstain_allowed` | 0.6596 [0.6434, 0.6756] | 0.531 | 0.340 | 0.359 |
| `sunlamp` | 1,396 | `abstain_allowed` | 0.8918 [0.8744, 0.9076] | 0.125 | 0.108 | 0.137 |
| synthetic | 4,797 | `answer_required` | 0.8989 [0.8900, 0.9073] | 0.928 | 0.030 | 0.968 |
| `lightbox` | 3,370 | `answer_required` | 0.3353 [0.3194, 0.3515] | 0.531 | 0.196 | 0.631 |
| `sunlamp` | 1,396 | `answer_required` | 0.0466 [0.0361, 0.0590] | 0.125 | 0.079 | 0.371 |

The set is 2.33° and 1.10% of the range under `abstain_allowed`, and 3.99° and 1.89% under `answer_required`.

- **Synthetic.** Coverage agrees with the nominal 0.90. The mean over 1,000 random re-splits of the frames is 0.9002.
  With synthetic calibration, this is the only domain where the guarantee applies; the HIL numbers are measurements.
- **`lightbox`.** 64.1% of the answered frames are silent failures, and 34.0% of all frames.
- **`sunlamp`.** Coverage looks nominal because 87.5% of the frames get no pose. Only 175 frames are answered, and 13.7%
  of them are covered.
- **True boxes.** With true instead of detected boxes, also in the calibration, coverage under `abstain_allowed` is
  0.558 on `lightbox` (64.7% answered) and 0.779 on `sunlamp` (24.6% answered).

![Every evaluated frame by outcome](assets/headline_outcomes.png)

### Other calibrations

The A1 score at α = 0.10 with `abstain_allowed`. The last two rows need labelled HIL images from the target domain.
Their coverage is the mean over 5 random draws of these images, the brackets are the envelope of the per-draw intervals,
and the radius is the median over the draws.

| Calibration data | `lightbox` coverage | Radius | `sunlamp` coverage | Radius |
| --- | --- | ---: | --- | ---: |
| Synthetic, one quantile | 0.6596 [0.6434, 0.6756] | 2.33° | 0.8918 [0.8744, 0.9076] | 2.33° |
| Synthetic, per range and confidence bin | 0.7561 [0.7412, 0.7705] | 3.57° | 0.9112 [0.8950, 0.9256] | 3.57° |
| Synthetic, weighted with unlabelled HIL images | 1.0000 [0.9989, 1.0000] | ∞ | 0.9979 [0.9937, 0.9996] | ∞ |
| 250 labelled HIL images | 0.9271 [0.9009, 0.9487] | 7.39° | 0.9192 [0.8927, 0.9420] | 3.95° |
| 1,000 labelled HIL images | 0.9101 [0.8959, 0.9238] | 6.63° | 0.9097 [0.8866, 0.9309] | 3.46° |

- Importance weighting fails here. A classifier separates synthetic from HIL features with an area under the curve of
  0.983 (`lightbox`) and 0.998 (`sunlamp`), and the 4,798 calibration weights have an effective sample size of 1.04 and
  1.60. The system abstains or returns an infinite set on all `lightbox` and all but 8 `sunlamp` frames. It answers 67
  of 3,370 `lightbox` and 114 of 1,396 `sunlamp` frames.
- 250 labelled images bring the mean A1 coverage above 0.90, with larger sets. Single draws can fall below: at 500
  images the lowest is 0.8902 on `lightbox` and 0.8782 on `sunlamp`. At 1,000 images, the means of B1 and B2 on
  `lightbox` (0.897) and A3 on `sunlamp` (0.898) are below 0.90.
- Abstentions still count as covered. With 1,000 labelled images, the sets cover 0.831 of the answered `lightbox` frames
  and 0.280 of the answered `sunlamp` frames. Under `answer_required`, the labelled calibrations give infinite sets,
  because PnP fails on more than 10% of the frames.

![Coverage and set size against the number of labelled HIL images](assets/few_label_recovery.png)

*Each HIL domain is split at random: poolA gives the labelled images, poolB is the test set everywhere. C2 is a pose
set scaled by a learned uncertainty (see [Method](#method)). "Answers" is the answer rate of A1.*

### All scores

One synthetic quantile, α = 0.10, `abstain_allowed`:

| Score | Synthetic coverage | Median set size | `lightbox` coverage | Median set size |
| --- | --- | --- | --- | --- |
| A1 | 0.8941 [0.8850, 0.9027] | 2.33°, 1.10% | 0.6596 [0.6434, 0.6756] | 2.33°, 1.10% |
| A2 | 0.8993 [0.8904, 0.9077] | 2.83°, 1.27% / 0.23% | 0.6682 [0.6521, 0.6841] | 2.83°, 1.27% / 0.23% |
| A3 | 0.8891 [0.8799, 0.8978] | 2.13°, 1.01% | 0.8504 [0.8380, 0.8623] | 4.53°, 2.15% |
| B1 | 0.8943 [0.8853, 0.9029] | 15.7 px | 0.6098 [0.5931, 0.6263] | 15.0 px |
| B2 | 0.8985 [0.8896, 0.9069] | 16.4 px | 0.6018 [0.5850, 0.6184] | 19.7 px |
| C1 | 0.9079 [0.8993, 0.9159] | 20.0 px | 0.7172 [0.7017, 0.7324] | 70.7 px |
| C2 | 0.8981 [0.8892, 0.9065] | 1.41°, 1.40% | 0.8160 [0.8025, 0.8290] | 2.83°, 2.45% |

A3, C1 and C2 grow their sets with the predicted difficulty of a frame and lose less coverage on `lightbox` than A1. B2,
which uses the spread of the heatmaps, loses more. All seven scores stay below 0.90. On synthetic frames, the interval
of A3 also lies below 0.90; its mean over the re-splits is 0.9000.

**Latency.** On an RTX A4000 desktop GPU (batch size 1, fp32), the variance head raises the p50 of the keypoint network
from 1.128 to 1.289 ms with TensorRT. A full frame with C1 and C2 sets goes from 14.64 to 16.28 ms at p50 with ONNX
Runtime on CUDA (64 synthetic frames). The p99 is 65.26 and 66.05 ms, because PnP takes 49.45 and 48.70 ms.

[`results/TABLES.md`](results/TABLES.md) has every score, α and calibration, and coverage by range and confidence.

## Method

Split conformal prediction turns a score, which measures how wrong a prediction is, into a set. The quantile q is the
⌈(n+1)(1-α)⌉-th smallest score on n calibration frames, and the set holds every pose or keypoint with a score up to q.
If calibration and test frames are exchangeable, the set covers the truth with probability at least 1-α. The probability
is an average over frames and calibration draws; it does not hold per frame, and it is no bound on the error.

| Score | Set | Scaled by |
| --- | --- | --- |
| A1 | rotation ball and translation ball | median synthetic errors and the predicted range |
| A2 | rotation ball, and a cylinder along the boresight | as A1; sizes are boresight / lateral |
| A3 | as A1 | also a decreasing function of the mean keypoint confidence |
| B1 | 11 discs around the keypoints | diagonal of the predicted box |
| B2 | 11 ellipses around the keypoints | second moment of the heatmaps |
| C1 | 11 ellipses around the keypoints | covariance from the variance head |
| C2 | as A1 | C1 covariance propagated through the PnP Jacobian |

- **Pipeline.** Detector, heatmap keypoints and PnP from spacecraft-pose-baseline (`keypoint_a2`), used without changes.
- **Splits.** The 11,994 synthetic validation frames are divided into `val_tune` (normalisers, model selection),
  `val_cal` (quantiles) and `val_test`.
- **Variance head.** Two convolutions on the frozen decoder predict a 2x2 covariance per keypoint. They train on the
  synthetic training images with a negative log-likelihood weighted by the predicted variance (β-NLL, Seitzer et al.,
  2022) and leave the keypoints unchanged. On `val_test` the negative log-likelihood is 3.054 nats per keypoint, against
  5.432 for the heatmap moments. Its raw 1-sigma ellipses hold 52.0% of the errors (Gaussian: 39.3%).
- **Keypoint sets to poses.** B1, B2 and C1 sets induce a pose set as in Yang & Pavone (2023) and Wang et al. (2025):
  all poses that project every visible keypoint into its region. This set is unbounded, because a pose that projects no
  keypoint into the image meets no constraint. No numeric comparison with these papers was run.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/poseconf/conformal/` | Quantiles, scores and sets, Mondrian and weighted variants, `ConformalPoseHead` |
| `src/poseconf/engine/`, `models/` | Evaluation on synthetic frames and under shift; variance head and its training |
| `src/poseconf/data/`, `export/` | Frame splits and prediction dumps; ONNX export and latency |
| `src/poseconf/baseline.py` | Interface to the pipeline in `external/spacecraft-pose-baseline` (git submodule) |
| `scripts/`, `configs/`, `splits/` | Command-line tools, their settings, and the frame names of each split |
| `results/` | Metrics, tables, and the calibrations in `results/calibration/` |

## Installation

Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
git clone --recurse-submodules https://github.com/kbasak01/pose-with-error-bars.git
cd pose-with-error-bars
uv venv --python 3.11 && source .venv/bin/activate
# without a GPU, use requirements-ci.txt
uv pip install -r external/spacecraft-pose-baseline/requirements.txt --index-strategy unsafe-best-match
uv pip install -e external/spacecraft-pose-baseline --no-deps
uv pip install -e .
```

These run without data, weights or a GPU:

```bash
python scripts/recalibration_example.py    # C1 calibrated for a simulated ship deck and another camera
make tables figures                        # results/TABLES.md and the plots, from results/*.json
```

## Data and weights

These steps need the [GitHub CLI](https://cli.github.com). The defaults in the example config match them.

```bash
cp configs/paths.local.example.yaml configs/paths.local.yaml
mkdir -p runs/vhead_a2_s1337
gh release download v1.0 -R kbasak01/pose-with-error-bars -D release
mv release/vhead_a2_s1337-best.pt runs/vhead_a2_s1337/best.pt

cd external/spacecraft-pose-baseline
mkdir -p data runs/detector runs/keypoint_a2
gh release download v1.0 -R kbasak01/spacecraft-pose-baseline -D release
mv release/detector-best.pt runs/detector/best.pt
mv release/keypoint_a2-best.pt runs/keypoint_a2/best.pt
curl -L -C - -O https://stacks.stanford.edu/file/druid:wv398fc4383/speedplusv2.zip    # SPEED+, 17 GB
unzip -q speedplusv2.zip -d data && mv data/speedplusv2 data/speedplus
make labels
make cache    # about 6 GB; only for training the variance head and the ONNX comparison
cd ../..
```

## Usage

```bash
make dump        # GPU: predictions of the pipeline and the variance head on all evaluation frames
make evaluate    # CPU: coverage on synthetic frames and under shift, calibration files
make tables figures
make deploy      # GPU: ONNX graphs, comparison with PyTorch, latency (needs TensorRT, dumps and the crop cache)
```

`python scripts/train_variance_head.py --out runs/new_head --result runs/new_head/training.json` trains the variance
head, and `python scripts/make_figures.py --figure domain_tour` draws the GIF from the dumps. Each script has `--help`.

`ConformalPoseHead.from_json("results/calibration/A1_abstain_allowed.json")` loads a saved calibration, and its
`predict` takes one frame; `scripts/recalibration_example.py` shows the calls. A calibration holds only for the networks
and the data it was computed with.

## Limitations

- All results are for one keypoint network and its detector. `lightbox` and `sunlamp` show a mock-up, not a flight.
- The baseline chose its checkpoint on all synthetic validation frames. Coverage between `val_cal` and `val_test` is not
  affected, but new synthetic images could behave differently.
- On synthetic frames, A1 covers 0.775 in the lowest confidence quintile and 0.991 in the highest.
- For α up to 0.05, the `answer_required` sets are infinite, because 7.2% of the synthetic frames get no pose.
- All C1 and C2 results are from one variance head (seed 1337). A second seed, evaluated on synthetic frames only,
  gives a loss of 3.073 and a C1 coverage of 0.9087. One of its 32 re-split checks deviates from the expected law.
- The exported variance head is not numerically equal to PyTorch. On 512 synthetic crops, the covariance factors differ
  by up to 2.86e-3 crop pixels in fp32, and the C1 radius by 6.95e-5 relative. In fp16 the C1 radius differs by up to
  8.3%, so use fp32.
- The latencies are from a desktop GPU and do not transfer to embedded hardware.

## License

The code is under the [MIT License](LICENSE). SPEED+ is under CC BY-NC-SA 4.0 and is not included. Its NonCommercial and
ShareAlike terms also apply to the released variance-head weights and to `assets/domain_tour.gif`.

- T. H. Park, M. Märtens, G. Lecuyer, D. Izzo and S. D'Amico, "SPEED+: Next-Generation Dataset for Spacecraft Pose
  Estimation across Domain Gap", IEEE Aerospace Conference, 2022.
  [doi:10.1109/AERO53065.2022.9843439](https://doi.org/10.1109/AERO53065.2022.9843439)
- H. Yang and M. Pavone, "Object Pose Estimation with Statistical Guarantees: Conformal Keypoint Detection and Geometric
  Uncertainty Propagation", CVPR, 2023. [arXiv:2303.12246](https://arxiv.org/abs/2303.12246)
- Wang et al., "Deterministic Object Pose Confidence Region Estimation", ICCV, 2025.
  [arXiv:2506.22720](https://arxiv.org/abs/2506.22720)
- R. J. Tibshirani, R. F. Barber, E. J. Candès and A. Ramdas, "Conformal Prediction Under Covariate Shift", NeurIPS,
  2019. [arXiv:1904.06019](https://arxiv.org/abs/1904.06019)
- M. Seitzer, A. Tavakoli, D. Antic and G. Martius, "On the Pitfalls of Heteroscedastic Uncertainty Estimation with
  Probabilistic Neural Networks", ICLR, 2022. [arXiv:2203.09168](https://arxiv.org/abs/2203.09168)

## Author

Kumardip Basak
