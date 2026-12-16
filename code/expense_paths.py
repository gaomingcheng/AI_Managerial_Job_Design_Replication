"""Estimate the two matched expense pathways."""

from pathlib import Path
import sys

import pandas as pd

from estimate import ctrl, firm_year, keys, result, roles, run, select_file, management_scopes

PATHWAYS = (
    ('Coordination', 'coordination_accounts', 'coordination_expenses_threshold_70'),
    ('Education', 'education_accounts', 'education_to_payroll_measure'),
)


def collapse_consistent(data, columns):
    """Keep one record per employer-year when supplied nonmissing values agree."""
    grouped = data.groupby(firm_year, sort=False, dropna=False)[columns]
    inconsistent = grouped.nunique().gt(1).any(axis=1)
    collapsed = grouped.first().loc[~inconsistent].reset_index()
    return collapsed, int(inconsistent.sum())


def expense_paths(panel):
    diagnostics = []
    for channel, dataset, variable in PATHWAYS:
        accounts, conflicts = collapse_consistent(select_file(dataset), [variable])
        linked = panel.merge(accounts, on=firm_year, how='left', validate='many_to_one')
        for management_scope in management_scopes:
            complete = linked.loc[linked.management_scope.eq(management_scope)].dropna(
                subset=[*keys, 'ai_disclosure', *ctrl, variable, *roles]
            ).copy()
            center, scale = complete[variable].mean(), complete[variable].std()
            if not scale > 0:
                raise ValueError(f'No expense variation in {channel} / {management_scope}')
            complete['standardized_expense'] = (complete[variable] - center) / scale
            used, *_ = run(complete, 'standardized_expense', ['ai_disclosure', *ctrl], f'{channel}_AI_Expense', management_scope)
            for duty in roles:
                total, *_ = run(complete, duty, ['ai_disclosure', *ctrl], f'{channel}_Duty', management_scope)
                conditional, *_ = run(
                    complete, duty, ['ai_disclosure', 'standardized_expense', *ctrl], f'{channel}_Expense_Duty', management_scope
                )
                if not (used.equals(total) and used.equals(conditional)):
                    raise ValueError(f'Matched path samples differ: {channel} / {management_scope} / {duty}')
            diagnostics.append(dict(channel=channel, management_scope=management_scope, input_variable=variable,
                                    conflicting_firm_years=conflicts, complete=len(complete),
                                    regression_n=len(used), mean=center, sd=scale))
    return diagnostics


def main():
    destination = Path(sys.argv[2])
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(expense_paths(select_file('role_panel'))).to_csv(
        destination / 'expense_path_samples.csv', index=False
    )
    pd.DataFrame(result).to_csv(destination / 'expense_path_estimates.csv', index=False)


if __name__ == '__main__':
    main()
