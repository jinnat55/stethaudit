<p align="center"><img src="submission/logo.png" width="120" alt="StethAudit logo"></p>

# StethAudit

**How much of a heart-sound model's score is real?** StethAudit audits phonocardiogram (PCG) machine-learning evaluations for patient leakage and acquisition shortcuts, and reports cost in the units of the 2022 PhysioNet Challenge. It is research and quality-assurance software. **It is not intended to diagnose, screen, triage or guide treatment of any individual, and it never shows a result for a single recording.**

Built for *AI for Medicine: A Global Student Hackathon on the Future of Care*.

- Live dashboard: `web/index.html` (one file, opens in any browser, no install). Hosted dashboard: https://huggingface.co/spaces/jinnatara/stethaudit (no install).
- Demo video: https://youtu.be/1WHud1LB6ZU.

### Audit your own split

Check any train/test split of CirCor for patient and person leakage, including leaks hidden by the 70 people recorded under two IDs:

```bash
python -m stethaudit.audit_split my_split.csv --id patient_id --split split --json report.json
```

The same check runs in the browser dashboard (paste or drop a CSV; nothing is uploaded). Exit code is 0 for a clean split and 1 when a person sits on both sides. The dashboard also has a 3D view of the three splits (one orb per person, built with three.js).

## The problem

Heart-sound papers often report very high accuracy. A common reason is that recordings from the same person end up in both the training and the test set, so the model can recognise the person instead of the sound. We take one public dataset, one set of models and one set of recordings, score them under three splits, and measure the difference.

## What we found (Evaluation)

Dataset: CirCor DigiScope v1.0.3 public training set, 3,163 recordings, 942 patient IDs. Primary task: murmur Present (179 patients) vs Absent (695), Unknown (68) excluded, leaving 816 people and 3,007 recordings. 70 people appear under two IDs (2014 and 2015 campaigns, linked by the `Additional ID` column); we merge them and group on the resulting **person**.

All numbers below come from 20 paired random 80/20 splits (seeds 0 to 19), the same data and model hyperparameters under each split. The tables are generated from `results/*.json`.

### 1. Leakage

AUROC for murmur Present vs Absent. "Inflation" is the random-recording-split score minus the person-split score, averaged over seeds. The interval is a bootstrap over the 20 paired seeds, so it reflects split-to-split variability, not uncertainty about a new population.

| Model | Random recording split | Split by person | Inflation per recording (95% CI, seeds >0) | Inflation per person (95% CI, seeds >0) | Cost gap (95% CI) |
|---|---|---|---|---|---|
| Extra trees (deep) | 0.778 | 0.717 | +0.061 (+0.043 to +0.076), 19/20 | +0.032 (+0.010 to +0.052), 15/20 | +592 (-108 to +1236) |
| Logistic regression | 0.765 | 0.735 | +0.031 (+0.013 to +0.050), 14/20 | +0.012 (-0.009 to +0.034), 12/20 | +795 (-39 to +1580) |
| Neural net (MLP, log-mel) | 0.756 | 0.720 | +0.037 (+0.013 to +0.060), 16/20 | +0.005 (-0.024 to +0.036), 11/20 | +582 (-184 to +1322) |
| Random forest | 0.763 | 0.717 | +0.046 (+0.026 to +0.065), 18/20 | +0.020 (-0.003 to +0.043), 11/20 | +675 (-21 to +1395) |

What this supports: the per-recording score is inflated by roughly 0.03 to 0.06 AUROC and the interval excludes zero for every model. What it does not support: a large inflation per person, or any cost difference. Several per-person and all cost intervals include zero. Grouping on the patient ID alone (split B in the code) still leaves about 16 people on both sides on average.

### 2. Cost

Mean cost per person under the 2022 Challenge clinical-outcome cost (Reyna et al., PLOS Digital Health 2023, equations 2 to 8: algorithm 10 per person, treatment 10,000, missed abnormal outcome 50,000, plus a non-linear expert-screening fee), computed per person, flagging the top 25% of scores (a fixed screening capacity, no tuned threshold).

| Policy | Cost per person |
|---|---|
| Refer everyone | 14,508 |
| Our four models (top 25%, person split) | 15,973 to 16,108 |
| Refer a random 25% | 18,053 |
| Refer no one | 22,523 |

Every model beats a random 25%, but none beats referring everyone. With 45% of people having an abnormal outcome and a 50,000 penalty per miss, "refer all 816" is the cheapest policy in this cost model. This says our simple detectors are weak under this cost model. It is not a result about any deployed product.

Per 1,000 people the best models miss about 285 abnormal outcomes and flag about 88 normal ones (reference: `results/leakage_summary.json`). These are proxies for missed follow-up and unnecessary follow-up, not counts of harm.

### 3. Acquisition shortcuts

| Attribute | AUROC from audio alone (person-grouped 5-fold) |
|---|---|
| age group | 0.768 |
| sex | 0.621 |
| pregnancy | 0.898 |
| recording site | 0.729 |
| campaign | 0.952 |

Audio reveals the 2014/2015 campaign almost perfectly, so something about the recording setup is audible. That is not evidence that a model uses it: murmur rates differ only modestly between campaigns (16.7% and 21.5%), and metadata alone predicts the label close to chance:

| Predictor, target | Per-person AUROC (95% CI, resampling people) |
|---|---|
| Metadata only, murmur | 0.552 (0.503 to 0.604) |
| Audio only, murmur | 0.746 (0.700 to 0.791) |
| Audio + metadata, murmur | 0.733 (0.686 to 0.782) |
| Metadata only, outcome | 0.562 (0.523 to 0.599) |
| Audio only, outcome | 0.652 (0.614 to 0.686) |
| Audio + metadata, outcome | 0.664 (0.627 to 0.698) |

Pregnancy and age are partly confounded because the public data has no age category for pregnant participants (74 missing, 70 pregnant). Treat the pregnancy row as descriptive.

## Method

| Choice | Setting |
|---|---|
| Features | RMS, zero-crossing rate, spectral centroid/bandwidth/rolloff, MFCC mean and std, six frequency-band energies, 40-band log-mel mean and std. 4 kHz audio, 512-point STFT. |
| Models | Logistic regression, random forest (200 trees), extra trees (300 trees), MLP (128, 64) on the same features. No deep CNN: the "neural" model is a small scikit-learn network, not a spectrogram CNN. |
| Splits | A: random stratified recordings. B: grouped by Patient ID. C: grouped by merged person. Same seed for all three. |
| Seeds | 0 to 19, paired. Saved person IDs for the person-split test sets: `splits/C_person_test_persons.json`. |
| Per-person score | Mean of a person's recording scores. |
| Cost operating point | Top 25% of person scores flagged (the Challenge's assumed optimal expert capacity). |
| Intervals | Paired bootstrap over seeds (leakage); bootstrap resampling people (probes). 2,000 / 500 rounds. |
| Probes | Random forest, 5-fold `GroupKFold` on person. |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh            # downloads CirCor v1.0.3 and verifies every SHA-256
bash scripts/run_all.sh                  # unit tests, then all experiments (about 6 minutes on 2 CPU cores, no GPU)
python scripts/make_readme.py            # regenerate the README tables from results/*.json
python scripts/make_web_data.py     # collects results for the dashboard
python scripts/make_scene_data.py   # seed-0 split data for the 3D view and the patient-to-person link table
python scripts/build_web.py              # rebuilds web/index.html from web/data.json
```

The first run extracts features (about one minute) and caches them in `.cache/`.

## Who benefits, and who could be harmed

- **Benefit:** researchers, students and QA teams who need to know whether a reported heart-sound score survives a leakage-free split, and reviewers who want a checklist for subject-independent evaluation.
- **Harm 1, false reassurance:** an audit that passes can make a weak model look validated. A pass is one check on one dataset.
- **Harm 2, subgroup claims:** the public set is mostly children, labels come from one annotator, and subgroups such as the 70 pregnant participants are far too small for fairness conclusions.
- **Harm 3, misuse as a diagnostic:** the repository contains a murmur classifier only as the object being audited. The dashboard shows cohort-level results and never a per-recording murmur result.

## Limitations

- Duplicate check: no exact duplicate WAV files (MD5) and no near-duplicate recordings across different people in the public training set (`scripts/check_duplicates.py`, `results/duplicates.json`). Other papers report overlap between the Challenge's official validation release and training release; we did not test that release here.
- Held-out data is our own split of the public 60%. The Challenge's hidden 40% is not available to us, so none of our numbers are comparable with Challenge rankings.
- Murmur labels come from a single annotator and "murmur present" is not a diagnosis. The cost model uses a separate expert outcome label.
- The leakage effect we measure is modest and model-dependent. Stronger deep models might show more, which we did not test.
- The cost model charges 50,000 per missed abnormal outcome, so it favours referring everyone at 45% prevalence. We report it as defined.
- Shortcut probes show what is detectable, not what any model actually uses.
- No prospective data, no external dataset, no stethoscope other than the CirCor device.
- Demand for a paid tool like this is unproven.

## With another month

A spectrogram CNN and a second dataset (PhysioNet/CinC 2016) to test cross-dataset transfer; permutation tests for shortcut use; support for users to upload their own predictions and metadata and get this report; and talking to developers of digital stethoscopes about whether a leakage report fits their validation process.

## Data, licences and attribution

- Data: Oliveira J. et al., *The CirCor DigiScope Phonocardiogram Dataset* v1.0.3, PhysioNet (2022), Open Data Commons Attribution License v1.0. Raw audio is not redistributed in this repository.
- Cost model and Challenge description: Reyna M. et al., *Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022*, PLOS Digital Health (2023).
- Closest prior work we know of: G-AUDIT (npj Digital Medicine, 2026), a modality-agnostic dataset-bias audit based on metadata; our contribution is a heart-sound-specific, person-level leakage and cost audit with reproducible splits.
- Code: MIT (see `LICENSE`).

## AI-tool disclosure

Planning, code and this README were produced with Claude (Anthropic) as a coding assistant, with ChatGPT used for an independent critique. All numbers in this repository come from code in this repository.

## Layout

```
stethaudit/   data.py (person graph), splits.py, metrics.py (cost, bootstrap), features.py, experiments.py, audit_split.py (+ circor_links.json)
tests/        unit tests for cost model, splits, bootstrap
scripts/      download_data.sh, run_all.sh, make_readme.py, make_web_data.py, build_web.py
results/      leakage_runs.csv, leakage_summary.json, probes.json, reference.json
splits/       saved test-person IDs for the person split
web/          index.src.html, data.json, scene.json, index.html (generated)
```
