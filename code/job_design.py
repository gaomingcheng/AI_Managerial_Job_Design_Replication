"""Test job-family coverage and cross-scope differences in advertised duties."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

from estimate import ctrl, firm_year, result, roles, run, select_file, management_scopes
from expense_paths import collapse_consistent

SCOPE_CODES = {'Firm-wide management': 'firm_wide_management', 'Unit management': 'unit_management', 'Operations management': 'operations_management'}
CONTRASTS = (('operations_management', 'unit_management'), ('operations_management', 'firm_wide_management'), ('unit_management', 'firm_wide_management'))


def estimate_coverage(panel):
    """Estimate coverage among employer-years with at least one coded management scope."""
    measures = ['ai_disclosure', *ctrl, 'province_code', 'industry_code']
    records, conflicts = collapse_consistent(panel, measures)
    present = (pd.crosstab([panel['employer_id'], panel['year']], panel['management_scope'])
               .reindex(columns=management_scopes).gt(0).astype(int))
    coverage_fields = {name: f'{code}_posted' for name, code in SCOPE_CODES.items()}
    present['multiple_management_scopes_posted'] = present.sum(axis=1).gt(1).astype(int)
    present = present.rename(columns=coverage_fields)
    outcomes = [*coverage_fields.values(), 'multiple_management_scopes_posted']
    data = records.merge(present, on=firm_year, validate='one_to_one')

    for outcome in outcomes:
        index, *_ = run(data, outcome, ['ai_disclosure', *ctrl], 'Coverage', 'Employer-year')
    return {
        'screened_firm_years': len(present), 'conflicting_firm_years': conflicts,
        'consistent_firm_years': len(data),
        'regression_n': len(index),
        **{f'mean_{name}': data.loc[index, name].mean()
           for name in outcomes},
    }


def estimate_duty_differences(panel):
    """Allow scope-specific slopes and effects and retain the joint cluster covariance."""
    data = panel.copy()
    terms = []
    for label, code in SCOPE_CODES.items():
        for variable in ('ai_disclosure', *ctrl):
            term = f'{variable}_{code}'
            data[term] = np.where(data.management_scope.eq(label), data[variable], 0)
            terms.append(term)
    for category in ('industry_code', 'province_code'):
        data[category] = data.groupby(['management_scope', category], sort=False, dropna=True).ngroup()

    rows = []
    for duty in roles:
        index, regressors, b, cov, df, _ = run(data, duty, terms, 'Stacked duties', 'All scopes')
        for group_a, group_b in CONTRASTS:
            w = np.zeros(len(regressors))
            w[regressors.index(f'ai_disclosure_{group_a}')] = 1
            w[regressors.index(f'ai_disclosure_{group_b}')] = -1
            estimate = w @ b
            se = np.sqrt(w @ cov @ w)
            rows.append({'duty': duty, 'difference': f'{group_a}-{group_b}', 'b': estimate,
                         'se': se, 'p': 2 * stats.t.sf(abs(estimate / se), df),
                         'n': len(index), 'clusters': df + 1})
    return pd.DataFrame(rows)


def main():
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    data = select_file('role_panel')
    coverage = estimate_coverage(data)
    pd.DataFrame([coverage]).to_csv(output / 'job_coverage_sample.csv', index=False)
    estimate_duty_differences(data).to_csv(output / 'duty_differences.csv', index=False)
    pd.DataFrame(result).to_csv(output / 'job_design_estimates.csv', index=False)


if __name__ == '__main__':
    main()
