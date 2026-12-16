# Artificial Intelligence, Decision Rights, and the Design of Managerial Jobs

Online Resource 2 · Empirical Economics  
Mingcheng Gao and Kangsi Zhang  
School of Economics, Dongbei University of Finance and Economics, Dalian 116025, Liaoning, China

## Run the analysis

From the unpacked archive, use Python 3.12.

```bash
python -m pip install -r requirements.txt
python run_analysis.py
```

With the dependencies installed, the script runs offline. It verifies checksums for the 19 compressed regression inputs, reproduces the estimates and model checks, and compares all result files with `reference_results/`. The default output is `reproduced_results/`. Use `--output PATH` to select another directory.

## Data and field definitions

`data/Variable_Dictionary.xlsx` gives the data field, English and Chinese labels, primary source and definition. The data and code use the same field names. The management scopes are Firm-wide management (企业统筹), Unit management (部门管理) and Operations management (现场运营).

| Input block | Primary source and measurement |
| --- | --- |
| Company, finance and governance | CSMAR company profiles, accounts, ownership and executive appointments. The `ceo_duality` indicator records whether the board chair also serves as chief executive (general manager). |
| AI and process disclosure | Listed-company annual reports. `ai_disclosure` uses the log of one plus AI keyword occurrences in MD&A. `high_process_innovation_disclosure` uses the supplied above-mean classification of annual-report process-innovation word counts. |
| Management scope and duties | 2016–2024 employer vacancy postings. Title classification uses ISCO-08, CNRDS appointments and Beisen profiles. Duties are coded from job descriptions using BERT-WWM. |
| Alternative AI recruitment measure | CNRDS recruitment data. `ai_recruitment_log` is the natural logarithm of one plus AI-related vacancy counts. |
| Administrative and coordination expenses | Listed-company accounts and annual-report notes. Detail amounts are summed over nine types of coordinated activity at each similarity threshold. |
| Education expenses | Company accounts and employee compensation disclosures. Archived ratios and growth are analyzed in the stored scales. |
| Survey diagnostics | China Employer–Employee Survey linked to the stated 2018 and 2019 city AI patent measures. The supplied extracts permit the province-level variation check. |

The archive contains matched analysis files with pseudonymous employer identifiers. The manuscript title page credits the archived release. The files below show exactly how the vacancy records enter the analysis.

| File | Inputs derived from vacancy records |
| --- | --- |
| `role_panel.csv.gz` | Firm–year–management-scope duty scores and the scope observations used to construct the advertised scope count |
| `individual_duties.csv.gz`, `alternative_duty_scores.csv.gz` | Ten individual duty scores and scores computed with alternative duty coding rules |
| `vacancy_text_features.csv.gz` | Summary measures of vacancy text used as regression controls |
| `lower_posting_volume.csv.gz`, `lower_posting_variety.csv.gz`, `eligible_roles.csv.gz` | Inputs for sensitivity analyses involving posting volume, variety and scope eligibility |
| `ai_vacancy_counts.csv.gz` | Employer–year AI vacancy counts in log form from the separate recruitment measure |

The analysis starts from these constructed inputs. Individual vacancy descriptions, annual-report full text and record-level human annotations are upstream data outside the archive. The employer–year scope count measures the breadth of scopes represented in the observable vacancy data.

## Classifier evaluation

`data/Classifier_Evaluation.xlsx` and `data/classifier_evaluation.csv` report the archived epoch-level aggregates and the stated 70/15/15 split. Epoch 48 is the checkpoint used for inference. The main run extracts its metrics to `classifier_epoch_48.csv`. Scaled accuracy denotes the multilabel overlap metric.

For class-level evaluation, `code/classifier_metrics.py` accepts a CSV with binary human and predicted labels for the same records. Prefix each of the ten `*_duty` fields in the variable dictionary with `human_` and `predicted_`, respectively. Use one labeled split per input file. Pass the file as the third argument after the data and output directories. The program reports the ten two-by-two confusion matrices and per-label precision, recall, F1 and accuracy.

## Estimation samples and table outputs

The 72,435 employer–year–scope records yield 71,001 records after the employer-year screen. Fixed-effect singleton removal leaves 70,940 baseline observations. The four-configuration comparison uses 12,830 Unit management observations. The job-coverage panel collapses consistent employer–year records and uses 53,292 observations after singleton removal.

The matched expense pathways join accounts and duties by employer-year. Both steps and the companion duty model use identical complete-case observations within a given expense and management scope. The pooled duty contrasts use scope-specific controls and interacted fixed effects, with clustering by employer across scopes.

| Manuscript output | Reproduction file |
| --- | --- |
| Table 1 and Appendix Table A1 | Definitions in the documents and `data/Variable_Dictionary.xlsx` |
| Table 2 and Appendix Table A2 | `summary.csv`, `sample_flow.csv` and baseline counts in `estimates.csv` |
| Tables 3–6 | `estimates.csv`; the cross-scope comparisons are in `duty_differences.csv` |
| Table 7 | `expense_path_estimates.csv` and `expense_path_samples.csv` |
| Tables 8–11 | `estimates.csv`, alternative-measure, text-control, AI-type and individual-duty models |
| Table 12 | `configuration_sample.csv`, Unit management |
| Tables 13–14 | `configuration_estimates.csv` and `configuration_wald.csv`, Unit management |
| Table 15 | `job_design_estimates.csv`, Coverage model, and `job_coverage_sample.csv` |
| Appendix Tables A3–A6 | `estimates.csv`, robustness and organization models |
| Appendix Table A7 | `survey_support.csv` |
| Appendix Table A8 | `configuration_estimates.csv`, Operations management |
