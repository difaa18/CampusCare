
import pandas as pd

BASE_FEATURES = [
    'Previous qualification (grade)',
    'Admission grade'
] + [
    f'Curricular units 1st sem ({x})'
    for x in [
        'credited', 'enrolled', 'evaluations',
        'approved', 'grade', 'without evaluations'
    ]
]

DERIVED_FEATURES = [
    'Approval Rate',
    'Unapproved Units',
    'Evaluation Rate',
    'Without Evaluation Rate',
    'Admission Grade Gap'
]

def add_features(X):
    d = X.loc[:, BASE_FEATURES].apply(
        pd.to_numeric, errors='raise'
    ).copy()

    e = d['Curricular units 1st sem (enrolled)']
    a = d['Curricular units 1st sem (approved)']
    v = d['Curricular units 1st sem (evaluations)']
    w = d['Curricular units 1st sem (without evaluations)']

    def ratio(x):
        return x.div(e.where(e.ne(0))).mask(e.eq(0), 0.0)

    d['Approval Rate'] = ratio(a)
    d['Unapproved Units'] = e - a
    d['Evaluation Rate'] = ratio(v)
    d['Without Evaluation Rate'] = ratio(w)
    d['Admission Grade Gap'] = (
        d['Admission grade']
        - d['Previous qualification (grade)']
    )

    return d
