"""Estimate AI slopes by chair/CEO duality and process innovation.

Usage: python code/configurations.py path/to/study/data results
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

from estimate import ctrl, office, roles, run, select_file, management_scopes

GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
SLOPES = ['separate_roles_lower_process_disclosure', 'separate_roles_higher_process_disclosure', 'duality_lower_process_disclosure', 'duality_higher_process_disclosure']
CONTRASTS = {
    'process_separate': [-1, 1, 0, 0],
    'process_dual': [0, 0, -1, 1],
    'duality_low': [-1, 0, 1, 0],
    'duality_high': [0, -1, 0, 1],
    'opposite_configurations': [0, 1, -1, 0],
    'difference_in_process_slopes': [1, -1, -1, 1],
}


def run_models(data, model, outcomes, labels):
    inferences, support, joint = [], [], []
    slope_terms = ['ai_disclosure', 'ai_disclosure_x_high_process_innovation_disclosure', 'ai_disclosure_x_ceo_duality', 'ai_disclosure_x_both_organization_indicators']
    regressors = list(dict.fromkeys(slope_terms + ['ceo_duality_x_high_process_innovation_disclosure', 'high_process_innovation_disclosure'] + ctrl))
    for management_scope in labels:
        scope_data = data.loc[data['management_scope'].eq(management_scope)]
        for y in outcomes:
            index, names, b, covariance, df, r2 = run(
                scope_data, y, regressors, model, management_scope,
            )
            sample = scope_data.loc[index]
            positions = [names.index(term) for term in slope_terms]
            transform = np.array([[1, p, d, d*p] for d, p in GROUPS])
            slopes = transform @ b[positions]
            v = transform @ covariance[np.ix_(positions, positions)] @ transform.T
            for key, weights in {**dict(zip(SLOPES, np.eye(4))), **CONTRASTS}.items():
                value = weights @ slopes
                se = np.sqrt(weights @ v @ weights)
                halfwidth = stats.t.ppf(.975, df) * se
                inferences.append(dict(model=model, management_scope=management_scope, outcome=y, term=key,
                                       b=value, se=se, lo=value-halfwidth, hi=value+halfwidth,
                                       p=2*stats.t.sf(abs(value/se), df), n=len(sample),
                                       firms=df+1, adjr2=r2))
            test = np.column_stack((-np.ones(3), np.eye(3)))
            diff = test @ slopes
            f = diff @ np.linalg.solve(test @ v @ test.T, diff)/len(diff)
            joint.append(dict(model=model, management_scope=management_scope, outcome=y, F=f,
                              p=stats.f.sf(f, len(diff), df), df_num=len(diff), df_den=df))
            if y == outcomes[0]:
                for d, p in GROUPS:
                    group = sample.loc[sample.ceo_duality.eq(d) & sample.high_process_innovation_disclosure.eq(p)]
                    assert len(group) > 0
                    support.append(dict(model=model, management_scope=management_scope, ceo_duality=d, high_process_innovation_disclosure=p,
                                        n=len(group), firms=group.employer_id.nunique(),
                                        ai_mean=group.ai_disclosure.mean(), ai_sd=group.ai_disclosure.std(),
                                        ai_zero=group.ai_disclosure.eq(0).mean(),
                                        ai_p10=group.ai_disclosure.quantile(.10), ai_p90=group.ai_disclosure.quantile(.90)))
    return inferences, support, joint


def main():
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    data = select_file('process_disclosure')
    assert not data.duplicated(office).any()
    assert set(data.ceo_duality.dropna().unique()) == set(data.high_process_innovation_disclosure.dropna().unique()) == {0, 1}
    data = data.assign(ceo_duality_x_high_process_innovation_disclosure=data.ceo_duality * data.high_process_innovation_disclosure,
                       ai_disclosure_x_high_process_innovation_disclosure=data.ai_disclosure * data.high_process_innovation_disclosure,
                       ai_disclosure_x_ceo_duality=data.ai_disclosure * data.ceo_duality,
                       ai_disclosure_x_both_organization_indicators=data.ai_disclosure * data.ceo_duality * data.high_process_innovation_disclosure)
    results, support, joint = run_models(data, 'roles', roles, management_scopes)
    for rows, file in [(results, 'configuration_estimates'), (support, 'configuration_sample'),
                       (joint, 'configuration_wald')]:
        pd.DataFrame(rows).to_csv(output / f'{file}.csv', index=False)


if __name__ == '__main__':
    main()
