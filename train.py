"""CampusCare: reproducible multiclass experiment; run from any directory."""
from pathlib import Path
import json
import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
FEATURES=['Previous qualification (grade)','Admission grade'] + [f'Curricular units 1st sem ({x})' for x in ['credited','enrolled','evaluations','approved','grade','without evaluations']]
LABELS=['Dropout','Enrolled','Graduate']
URL='https://archive.ics.uci.edu/static/public/697/data.csv'

def load_data(path=ROOT/'data/data.csv'):
    path=Path(path)
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        try:
            raw=pd.read_csv(URL,sep=None,engine='python',encoding='utf-8-sig')
            raw.to_csv(path,index=False)
        except Exception as e:
            raise RuntimeError('Unduh ZIP resmi UCI, ekstrak data.csv ke folder data/, lalu ulangi.') from e
    raw=pd.read_csv(path,sep=None,engine='python',encoding='utf-8-sig')
    raw.columns=raw.columns.str.strip()
    absent=set(FEATURES+['Target'])-set(raw.columns)
    if absent: raise ValueError(f'Kolom tidak ditemukan: {absent}')
    return raw

def preprocess(raw):
    # Exact duplicate full records only; do not deduplicate projected academic features.
    d=raw.drop_duplicates().copy()
    if not d.Target.isin(LABELS).all(): raise ValueError('Label tidak sesuai UCI.')
    X=d[FEATURES].apply(pd.to_numeric,errors='raise')
    return X,d.Target

def candidates():
    return {
      'Dummy (baseline)':make_pipeline(SimpleImputer(strategy='median'),DummyClassifier(strategy='most_frequent')),
      'Logistic Regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42)),
      'K-Nearest Neighbors':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),KNeighborsClassifier(n_neighbors=15,weights='distance')),
      'Decision Tree':make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(max_depth=7,min_samples_leaf=10,class_weight='balanced',random_state=42)),
      'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=200,min_samples_leaf=4,class_weight='balanced',random_state=42,n_jobs=1)),
      'Gradient Boosting':make_pipeline(SimpleImputer(strategy='median'),GradientBoostingClassifier(n_estimators=100,max_depth=3,random_state=42))}

def experiment(raw,out=ROOT/'outputs'):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    X,y=preprocess(raw)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    models=candidates(); rows=[]
    for name,est in models.items():
        r=cross_validate(est,Xtr,ytr,cv=cv,scoring={'f1_macro':'f1_macro','accuracy':'accuracy','balanced_accuracy':'balanced_accuracy'},n_jobs=1)
        rows.append({'model':name,'cv_f1_macro':r['test_f1_macro'].mean(),'cv_f1_std':r['test_f1_macro'].std(),'cv_accuracy':r['test_accuracy'].mean(),'cv_balanced_accuracy':r['test_balanced_accuracy'].mean()})
    scores=pd.DataFrame(rows).sort_values('cv_f1_macro',ascending=False)
    best=scores[scores.model!='Dummy (baseline)'].iloc[0].model
    estimator=clone(models[best]).fit(Xtr,ytr); pred=estimator.predict(Xte)
    report=classification_report(yte,pred,labels=LABELS,output_dict=True,zero_division=0)
    meta={'best_model':best,'raw_rows':len(raw),'clean_rows':len(X),'raw_features':len(raw.columns)-1,'duplicates_removed':len(raw)-len(X),'train_rows':len(Xtr),'test_rows':len(Xte),'test_accuracy':accuracy_score(yte,pred),'test_f1_macro':f1_score(yte,pred,average='macro'),'test_balanced_accuracy':balanced_accuracy_score(yte,pred),'dropout_recall':report['Dropout']['recall'],'sklearn_version':sklearn.__version__,'feature_ranges':{c:[float(Xtr[c].min()),float(Xtr[c].max())] for c in FEATURES},'feature_medians':{c:float(Xtr[c].median()) for c in FEATURES}}
    scores.to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv')
    pd.DataFrame(confusion_matrix(yte,pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/'confusion_matrix.csv')
    # Interpret on held-out data; do not use to reselect or tune model.
    imp=permutation_importance(estimator,Xte,yte,scoring='f1_macro',n_repeats=5,random_state=42,n_jobs=1)
    pd.DataFrame({'feature':FEATURES,'importance':imp.importances_mean}).sort_values('importance',ascending=False).to_csv(out/'importance.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    joblib.dump(estimator,out/'model.joblib',compress=3)
    pd.DataFrame({'count':y.value_counts()}).to_csv(out/'class_distribution.csv')
    return scores,meta

if __name__=='__main__':
    scores,meta=experiment(load_data()); print(scores.to_string(index=False)); print(json.dumps(meta,indent=2))
