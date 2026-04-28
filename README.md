# 🏥 Improving Silent Failures in Clinical AI Systems
**COOP-II (22CS421) – Internal Evaluation III**  
Department of Computer Science & Engineering  
Chitkara University Institute of Engineering & Technology  
BE-CSE Batch 2022 | 8th Semester (Zeta Cluster)

---

## 👥 Team Members

| Name | Email |
|------|-------|
| Aditya Kapila | aditya1193.be22@chitkara.edu.in |
| Arshdeep | arshdeep1364.be22@chitkara.edu.in |
| Rubez Singla | rubez2188.be22@chitkara.edu.in |
| Rupika Mangal | rupika2195.be22@chitkara.edu.in |
| Dr. Shikha Tuteja | shikha.1290@chitkara.edu.in |

---

## 📌 Problem Statement

Clinical AI systems increasingly assist doctors with diagnosis, risk assessment, and treatment planning. However, these systems can generate high-confidence predictions that are clinically incorrect — without triggering any visible error or alert. This failure mode, called **silent failure**, directly jeopardises patient safety.

This project builds a **model-neutral Reliability Assurance Framework** to detect and mitigate silent failures across the full clinical AI lifecycle. It addresses four root causes — model overconfidence, training data bias, data distribution shift, and lack of interpretability — through calibrated confidence estimation, explainability, continuous monitoring, and human-in-the-loop oversight.

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full demo (all 4 experiments)
python run_demo.py
```

> ✅ **No external data files needed** — a synthetic MIMIC-III style clinical dataset (3,000 records) is generated automatically within the script.

---

## 📊 Dataset Overview

| Property | Value |
|----------|-------|
| Total records | 3,000 (synthetic, MIMIC-III style) |
| Task | 30-day ICU mortality prediction (binary) |
| Train / Val / Test split | 70% / 15% / 15% |
| Input features | 12 clinical variables |
| Target variable | `mortality_30d` (0 = survived, 1 = deceased) |
| Demographics | Age groups, Sex, Ethnicity (5 groups) |
| Validation datasets (prospective) | CheXpert (224,316 radiographs), MIMIC-III (38,000 ICU records) |

### Features Used

| Feature | Description |
|---------|-------------|
| `age` | Patient age (years) |
| `gcs_score` | Glasgow Coma Scale score |
| `systolic_bp` | Systolic blood pressure (mmHg) |
| `sofa_score` | Sequential Organ Failure Assessment score |
| `vent_flag` | Binary — 1 if mechanically ventilated |
| `heart_rate` | Heart rate (bpm) |
| `resp_rate` | Respiratory rate (breaths/min) |
| `spo2` | Oxygen saturation (%) |
| `wbc` | White blood cell count (×10³/µL) |
| `creatinine` | Serum creatinine (mg/dL) |
| `glucose` | Blood glucose (mg/dL) |
| `sex` | Binary sex (encoded) |

---

## 🏗️ Framework Architecture

| Module | Component | Description |
|--------|-----------|-------------|
| `src/confidence.py` | Confidence Estimation | Temperature Scaling + Monte Carlo Dropout (K=30) |
| `src/explainability.py` | Explainability | SHAP (Shapley values) + LIME (local approximation) |
| `src/monitoring.py` | Distribution Monitoring | KS test + PSI + subgroup-stratified drift detection |
| `src/hitl.py` | Human-in-the-Loop | Flag management, prediction queuing, override logging |
| `src/pipeline.py` | Integration Pipeline | End-to-end orchestration of all four components |
| `src/data_generator.py` | Data | Synthetic MIMIC-III style clinical dataset generator |
| `src/visualizer.py` | Visualisation | All experiment plots and dashboard generation |
| `tests/test_all.py` | Testing | Comprehensive unit and integration test suite |

---

## 🤖 Reliability Components

### Component 1 — Confidence Estimation

| Method | Key Config |
|--------|-----------|
| Temperature Scaling | T optimised via L-BFGS on held-out calibration set |
| Monte Carlo Dropout | K = 30 stochastic forward passes, p = 0.5 |
| Flagging threshold τ_conf | Calibrated to deployment clinical risk tolerance |

### Component 2 — Explainability

| Method | Type | Output |
|--------|------|--------|
| SHAP | Global + local attribution | Shapley value rankings per prediction |
| LIME | Local approximation | Top features driving individual prediction |

### Component 3 — Distribution Monitoring

| Monitor | Method | Alert Threshold |
|---------|--------|----------------|
| Feature drift | Kolmogorov-Smirnov test | Context-calibrated per feature |
| Prediction drift | Population Stability Index (PSI) | PSI > 0.2 |
| Fairness | Subgroup-stratified AUROC / Accuracy | Configurable disparity threshold |

---

## 📈 Experiment Results

### Experiment 1 — Calibration Evaluation

| Metric | Before Calibration | After Calibration | Change |
|--------|-------------------|------------------|--------|
| Expected Calibration Error (ECE) | 0.0549 | 0.0414 | **−24.6% ✓** |
| Maximum Calibration Error (MCE) | 0.7561 | 0.7634 | Marginal |
| Temperature T | — | 1.0545 | — |

### Experiment 2 — Uncertainty Flagging (MC Dropout)

| Metric | Unflagged | Flagged | Gap |
|--------|-----------|---------|-----|
| Prediction Accuracy | 78.62% | 71.21% | **7.4 pp lower** |
| Proportion of Predictions | 70.7% | 29.3% | — |
| Expected gap (UQ literature) | — | — | 20–30 pp |

### Experiment 3 — Distribution Shift Detection

| Monitoring Method | First Alert | vs. Baseline |
|------------------|-------------|--------------|
| KS Statistical Monitoring (proposed) | **10% shift** | 55+ pp earlier ✓ |
| Accuracy Threshold (baseline) | ~65% shift | Reference |

### Experiment 4 — Subgroup Performance Analysis

| Ethnicity | AUROC | Accuracy | Note |
|-----------|-------|----------|------|
| White | 0.637 | 72.7% | Reference group |
| Black | 0.668 | 82.8% | Higher accuracy, varied AUROC |
| Hispanic | 0.701 | 72.5% | Highest AUROC |
| Asian | 0.583 | 78.1% | Lowest AUROC ⚠ |
| Other | 0.622 | 64.3% | Lowest accuracy ⚠ |

### Human-in-the-Loop Oversight

| Metric | Value |
|--------|-------|
| Predictions queued for review | 132 |
| Avg confidence of flagged predictions | 40.4% |

---

## 📉 Visualisations Produced

- **Calibration Curves** — Reliability diagrams before and after Temperature Scaling
- **ECE Comparison Bar Chart** — Softmax baseline vs. calibrated model
- **Flagging Accuracy Plot** — Accuracy comparison for flagged vs. unflagged predictions
- **Distribution Shift Detection Plot** — KS/PSI monitoring vs. accuracy-threshold monitoring over time
- **Subgroup Performance Chart** — AUROC and accuracy by ethnicity and age group
- **SHAP Feature Importance Chart** — Top clinical predictors ranked by Shapley value
- **Full Dashboard** — All four experiments consolidated into a single monitoring view
- **Sample Clinical Report** — Per-patient AI reliability report with SHAP attributions

---

## 🔑 Key Findings

- Temperature Scaling reduced ECE by **24.6%**, consistent with Guo et al. (2017) predictions of 25–40%
- MC Dropout flagging isolated lower-reliability predictions with a **7.4 pp accuracy gap**
- KS statistical monitoring detected distribution shift at **10% mixture** — versus ~65% for accuracy-threshold monitoring, offering a far wider clinical response window
- Subgroup AUROC ranged from **0.583 (Asian) to 0.701 (Hispanic)** — a 12 pp disparity invisible in aggregate metrics
- Top SHAP predictors — **GCS Score, Systolic BP, and Age** — are clinically consistent with ICU risk stratification guidelines
- The framework is **model-agnostic** and requires no modification to the underlying clinical AI model

---

## 🔭 Future Scope

- Prospective validation on real institutional clinical data (full CheXpert and MIMIC-III) across multiple hospital systems
- Development of clinician-facing interfaces communicating reliability signals in intuitive clinical formats
- Online/continual learning approaches enabling automatic model adaptation to detected distribution shifts
- Extension of subgroup monitoring to intersectional demographic categories and social determinants of health (SDOH)
- Regulatory pathway development for continuous performance monitoring as a mandated governance component of clinical AI approval
- Integration with hospital EHR systems via HL7 FHIR APIs for real-time deployment

---

## 📄 Research Paper

This project is accompanied by a research paper:

> **"Improving Silent Failures in Clinical AI Systems"**  
> Rupika Mangal, Rubez Singla, Arshdeep, Aditya Kapila, Dr. Shikha Tuteja  
> Chitkara University Institute of Engineering & Technology, Patiala, Punjab, India

---

## 📚 Key References

1. Z. Obermeyer and E. J. Emanuel, "Predicting the future — Big data, machine learning, and clinical medicine," *N. Engl. J. Med.*, vol. 375, no. 13, pp. 1216–1219, 2016.
2. J. Wiens et al., "Do no harm: A roadmap for responsible machine learning for health care," *Nature Medicine*, vol. 25, pp. 1337–1340, 2019.
3. C. Guo et al., "On calibration of modern neural networks," in *Proc. ICML*, 2017.
4. Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in *Proc. ICML*, 2016.
5. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *NeurIPS*, 2017.
6. M. T. Ribeiro, S. Singh, and C. Guestrin, "Why should I trust you? Explaining the predictions of any classifier," in *Proc. ACM SIGKDD*, 2016.
7. S. Rabanser, S. Günnemann, and Z. C. Lipton, "Failing loudly: An empirical study of methods for detecting dataset shift," *NeurIPS*, 2019.
8. L. Seyyed-Kalantari et al., "Underdiagnosis bias of AI algorithms applied to chest radiographs in under-served patient populations," *Nature Medicine*, vol. 27, pp. 2176–2182, 2021.
9. J. Irvin et al., "CheXpert: A large chest radiograph dataset with uncertainty labels," in *Proc. AAAI*, 2019.
10. A. E. W. Johnson et al., "MIMIC-III, a freely accessible critical care database," *Sci. Data*, vol. 3, 2016.

---

## ⚖️ License

This project was developed for academic purposes as part of **COOP-II (22CS421)** at Chitkara University. All rights reserved by the authors.
