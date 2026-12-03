# StethAudit

**How much of a heart-sound score is real?** StethAudit measures how much a heart-sound model's score is inflated when the same person appears in both training and testing, and lets anyone audit their own split. It is research and quality-assurance software. It does not diagnose, screen or triage anyone, and it never shows a result for a single recording.

## Inspiration
Heart-sound (phonocardiogram) papers report impressive scores, but many split recordings at random. In the public CirCor DigiScope set, one child has several recordings, and 70 people were recorded twice under two different patient IDs. A random split, and even a split grouped by patient ID, lets the same person land on both sides. We wanted to know how much that matters, and to give people a way to check.

## What it does
- **3D split view:** every orb is a person on a training or test island. Random recordings put 407 people on both sides (seed 0). Grouping by patient ID leaves 22 hidden leaks, people with two IDs. Grouping by person leaves none.
- **Split auditor:** paste or drop a CSV (patient ID, split) and get patient-level and person-level overlap, hidden leaks and the share of test rows affected. Runs in the browser; the same check is `python -m stethaudit.audit_split`.
- **Measured inflation:** 4 models x 20 paired seeds, same recordings, only the split changes. Extra trees score 0.778 with a random split and 0.717 grouped by person (gap +0.061, 95% CI +0.043 to +0.076). Per person, the gap is +0.032 for extra trees (CI above zero) and smaller for the other three models (CIs include zero), and we say so.
- **Cost view:** the 2022 PhysioNet Challenge outcome-cost model. No model beats "refer everyone" in that cost model; we report it next to accuracy.
- **Shortcut probes:** audio reveals the recording campaign almost perfectly (AUROC 0.95), yet metadata alone is close to chance for the label. Detectable is not proven used, and we say that too.
- **Recording check:** waveform, spectrogram and quality checks for a WAV file, in the browser. No murmur result.

## How we built it
Python (scikit-learn, librosa) on the public CirCor DigiScope v1.0.3 training set (3,163 recordings, 942 patient IDs, 872 people after linking IDs). Person groups come from a union-find over patient ID and the "Additional ID" field. Three splits, four models (logistic regression, random forest, extra trees, MLP on log-mel statistics), 20 paired seeds, paired and person-level bootstrap intervals, and the cost model from Reyna et al. (PLOS Digital Health 2023). The dashboard is one HTML file with three.js for the 3D view. CPU only; the whole pipeline runs in about six minutes on two cores. Tests cover the cost model, splits, bootstrap and the auditor (11 pass). Checksums for the data are verified on download.

## Evaluation
**Who benefits.** Researchers, students and QA teams who need to know whether a reported heart-sound score survives a leakage-free split, and reviewers who want a subject-independent checklist.

**Who could be harmed.**
- False reassurance: a passing audit can make a weak model look validated. A pass is one check on one dataset, never clearance.
- Subgroup claims: the public set is mostly children, murmur labels come from one annotator, and subgroups such as the 70 pregnant participants are far too small for fairness conclusions.
- Misuse as a diagnostic: the repository contains a murmur classifier only as the object being audited. The dashboard shows cohort-level results and no per-recording result.

**Limitations.** Our held-out data is our own split of the public 60%, so numbers are not comparable with Challenge rankings. The leakage effect we measure is modest and model-dependent; stronger deep models might show more, which we did not test. The cost model favours referring everyone at 45% abnormal prevalence. Shortcut probes show what is detectable, not what a model uses. No external dataset, no prospective data. We found no exact or near-duplicate recordings across people in the public set, but we did not test the Challenge's validation release. Demand for a paid tool like this is unproven.

**With another month.** A spectrogram CNN and a second dataset (PhysioNet/CinC 2016) to test cross-dataset transfer; permutation tests for shortcut use; user-uploaded predictions with a full report; and conversations with digital-stethoscope developers about whether a leakage report fits their validation process.

## Evidence the problem is real
The literature already names this risk. A 2026 systematic review of phonocardiogram machine learning lists missing patient-level separation as a high risk of data leakage (https://www.tandfonline.com/doi/full/10.1080/10255842.2026.2690183). A 2026 Frontiers paper recommends subject-level partitioning as a routine safeguard (https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2026.1927399/full). Another group reports that the official PhysioNet 2016 split has patients on both sides and removed them before training (https://arxiv.org/pdf/2509.23454). The stakes are practical: FDA-cleared AI stethoscopes are now sold to clinicians, for example Eko's CORE 300 at $199 plus a $119.99 yearly AI subscription (https://hlth.com/insights/news/eko-health-launches-fda-cleared-core-300-stethoscope-with-ai-assisted-heart-murmur-detection), so how such scores are validated matters. What we have not shown is that anyone would pay for an audit tool; we have not interviewed buyers.

## Attribution
Data: Oliveira J. et al., The CirCor DigiScope Phonocardiogram Dataset v1.0.3, PhysioNet (2022), Open Data Commons Attribution License 1.0. Raw audio is not redistributed. Cost model: Reyna M. et al., George B. Moody PhysioNet Challenge 2022, PLOS Digital Health (2023). Libraries: scikit-learn, librosa, NumPy, pandas, three.js. Code is MIT-licensed.

## AI-tool disclosure
Planning, code, this description and the demo voiceover (Kokoro text-to-speech) were produced with Claude (Anthropic) as a coding assistant, with ChatGPT used for an independent critique; all numbers come from code in the repository.

## Built with
python, scikit-learn, librosa, three.js, javascript, html, hugging-face-spaces

## Links
Code: https://github.com/jinnat55/stethaudit
Try it, no install: https://huggingface.co/spaces/jinnatara/stethaudit
