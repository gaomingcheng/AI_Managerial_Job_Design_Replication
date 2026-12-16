"""Estimate the AI-user sample from public analysis data (Python 3, numpy, pandas, scipy)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

root=Path(sys.argv[1])
ctrl=['firm_age','leverage','asset_growth','net_profit_growth','independent_director_share','ceo_duality','state_ownership']
management_scopes=['Firm-wide management','Unit management','Operations management']
roles=['information_handling_score','decision_and_resolution_score','liaison_and_coordination_score']
keys=['employer_id','year','province_code','industry_code']
office=['employer_id','year','management_scope']
firm_year=['employer_id','year']
result=[]

def raw(n):
    return pd.read_csv(root / f'{n}.csv.gz', float_precision='round_trip')

def factors(d,cols):
    return pd.factorize(d[cols[0]] if len(cols)==1 else pd.MultiIndex.from_frame(d[cols]))[0]

def absorb(a,g,h):
    n=len(a)
    G,H=np.bincount(g),np.bincount(h)
    i=np.arange(n)
    X=sparse.csr_matrix((np.r_[1/np.sqrt(G[g]),1/np.sqrt(H[h])],(np.r_[i,i],np.r_[g,h+len(G)])),shape=(n,len(G)+len(H)))
    return np.column_stack([v-X@sparse.linalg.lsmr(X,v,atol=1e-12,btol=1e-12,maxiter=5000)[0] for v in a.T])

def run(d,y,x,key,label,z=None):
    x=list(dict.fromkeys(x))
    cols=list(dict.fromkeys([y,*x,*(z or []),*keys]))
    s=d[cols].dropna()
    while True:
        g=factors(s,['industry_code','year']); h=factors(s,['province_code','year'])
        ok=(np.bincount(g)[g]>1)&(np.bincount(h)[h]>1)
        if ok.all():break
        s=s.loc[ok]
    v=list(dict.fromkeys([y,*x,*(z or [])]))
    a=absorb(s[v].to_numpy(float),g,h)
    Y=a[:,0]; X=a[:,[v.index(k) for k in x]]
    if z:
        Z=a[:,[v.index(k) for k in z]]
        Xhat=Z@np.linalg.lstsq(Z,X,rcond=None)[0]
    else:Xhat=X
    B=np.linalg.lstsq(Xhat,Y,rcond=None)[0]
    u=Y-X@B
    n,k=X.shape
    if np.linalg.matrix_rank(Xhat)<k:raise ValueError((key,label,y,x))
    j=factors(s,['employer_id']); G=j.max()+1
    gx=g.max()+1; hx=h.max()+1
    comp=connected_components(sparse.coo_matrix((np.ones(n),(g,h+gx)),shape=(gx+hx,gx+hx)),directed=False,return_labels=False)
    dof=n-k-gx-hx+comp
    scores=np.column_stack([np.bincount(j,q*u) for q in Xhat.T])
    inv=np.linalg.inv(Xhat.T@Xhat)
    V=(G/(G-1))*((n-1)/dof)*inv@(scores.T@scores)@inv
    se=np.sqrt(V.diagonal())
    df=G-1
    p=2*stats.t.sf(abs(B/se),df)
    yr=s[y].to_numpy(float)
    r2=1-(u@u/dof)/(yr.var(ddof=1)) if not z else np.nan
    def save(name,b,std,pval):
        crit=stats.t.ppf(.975,df)*std
        result.append(dict(model=key,management_scope=label,y=y,term=name,b=b,se=std,p=pval,n=n,
                           adjr2=r2,clusters=G,lo=b-crit,hi=b+crit))
    for i,name in enumerate(x):
        save(name,B[i],se[i],p[i])
    if key in {'Dual','Process'}:
        w=np.zeros(len(x));w[x.index('ai_disclosure')]=1;w[x.index('mod')]=1
        b=w@B; std=np.sqrt(w@V@w)
        save('slope1',b,std,2*stats.t.sf(abs(b/std),df))
    return s.index, x, B, V, df, r2

base=raw('role_panel')
keep=raw('eligible_roles')
# Screen at the firm-year level before estimating any coefficient.
ids=pd.MultiIndex.from_frame(base[office])
eligible=pd.MultiIndex.from_frame(keep[office])
assert ids.is_unique and eligible.is_unique and eligible.isin(ids).all()
excluded_firms=pd.MultiIndex.from_frame(base.loc[~ids.isin(eligible),firm_year].drop_duplicates())
def select_file(n):
    d=raw(n)
    m=pd.MultiIndex.from_frame(d[firm_year])
    return d.loc[~m.isin(excluded_firms)].copy()

def cross(d,key,x,ys=roles,controls=ctrl):
    for y in ys:
        for t in management_scopes:
            run(d.loc[d['management_scope'].eq(t)],y,x+controls,key,t)

def main():
    output=Path(sys.argv[2])
    output.mkdir(parents=True,exist_ok=True)
    d=select_file('role_panel')
    summary=[]
    for t,s in [('All',d),*((t,d[d['management_scope'].eq(t)]) for t in management_scopes)]:
        for x in ['ai_disclosure',*roles,*ctrl]:
            v=s[x].dropna()
            summary.append(dict(management_scope=t,var=x,n=len(v),mean=v.mean(),sd=v.std(),median=v.median(),min=v.min(),max=v.max()))
    pd.DataFrame(summary).to_csv(output/'summary.csv',index=False)
    counts = []
    for label, sample in [('Full analysis panel', base),
                          ('Industry and business-scope screen', keep),
                          ('Firm-year screened panel', d)]:
        for management_scope, rows in [('All', sample), *sample.groupby('management_scope', sort=False)]:
            counts.append({'sample': label, 'management_scope': management_scope, 'records': len(rows),
                           'firm_years': len(rows[firm_year].drop_duplicates()),
                           'firms': rows.employer_id.nunique()})
    pd.DataFrame(counts).to_csv(output / 'sample_flow.csv', index=False)
    pd.DataFrame([{'full':len(base),'retained':len(d),'excluded':len(base)-len(d)}]).to_csv(output/'sample.csv',index=False)
    survey = []
    for dataset, topic, variable, year in [
        ('survey_communication', 'Communication ratings', 'ai_patent_exposure_2019', 2019),
        ('survey_training', 'Training expenses', 'ai_patent_exposure_2019', 2019),
        ('survey_training', 'Training expenses', 'ai_patent_exposure_2018', 2018),
    ]:
        s = raw(dataset)[['province_code', variable]].dropna()
        distinct = s.groupby('province_code')[variable].nunique()
        survey.append({'topic': topic, 'patent_year': year, 'nonmissing': len(s),
                       'provinces': len(distinct), 'provinces_with_variation': int(distinct.gt(1).sum())})
    pd.DataFrame(survey).to_csv(output / 'survey_support.csv', index=False)
    cross(d,'OLS0',['ai_disclosure'],controls=[])
    cross(d,'OLS',['ai_disclosure'])
    iv=select_file('instrument_panel')
    for t in management_scopes:
        s=iv.loc[iv['management_scope'].eq(t)]
        run(s,'ai_disclosure',['cubic_ai_instrument']+ctrl,'First',t)
        for y in roles:run(s,y,['ai_disclosure']+ctrl,'IV',t,z=['cubic_ai_instrument']+ctrl)
    for n, g,ys in [('coordination_accounts','Coordination',['operating_and_administrative_expenses','coordination_expenses_threshold_80','coordination_expenses_threshold_70']),('education_accounts','Knowledge',['education_expense_ratio_measure','education_expense_ratio_growth_measure','education_to_payroll_measure'])]:
        s=select_file(n)
        for y in ys:run(s,y,['ai_disclosure']+ctrl,g,'All')
    for g,n,x,ys,extras in [('Density','ai_text_density','ai_keyword_share',roles,[]),('Hiring','ai_vacancy_counts','ai_recruitment_log',roles,['mean_education_requirement','mean_experience_requirement']),('RoleScale','alternative_duty_scores','ai_disclosure',['information_handling_alternative','decision_and_resolution_alternative','liaison_and_coordination_alternative'],[])]:
        cross(select_file(n),g,[x],ys,ctrl+extras)
    text_controls=['vacancy_character_count','vacancy_log_word_count','vacancy_education_level','vacancy_experience_years','job_complexity_component','average_sentence_length','abstract_word_share','duty_keyword_density','hr_jargon_density','vacancy_structure_score','posting_volume_log','occupation_breadth_log']
    cross(select_file('vacancy_text_features'),'Style',['ai_disclosure'],controls=ctrl+text_controls)
    cross(select_file('lower_posting_volume'),'Intensity',['ai_disclosure'])
    cross(select_file('lower_posting_variety'),'Variety',['ai_disclosure'])
    cross(base,'Full',['ai_disclosure'])
    cross(select_file('public_health'),'PublicHealth',['ai_disclosure','public_health_exposure'])
    types=select_file('ai_types')
    for x in ['autonomous_ai_disclosure','assistance_ai_disclosure']:cross(types,x,[x])
    cross(types,'Joint types',['autonomous_ai_disclosure','assistance_ai_disclosure'])
    cross(select_file('individual_duties'), 'Duties', ['ai_disclosure'], ['monitor_duty', 'disseminator_duty', 'spokesperson_duty', 'entrepreneur_duty', 'troubleshooter_duty', 'resource_allocator_duty', 'negotiator_duty', 'figurehead_duty', 'leader_duty', 'liaison_duty'])
    p=select_file('process_disclosure')
    for s,key,x in [(select_file('approval_authority'),'Dual','ceo_duality'),(p,'Process','high_process_innovation_disclosure')]:
        s=s.assign(mod=s.ai_disclosure*s[x])
        cross(s,key,['ai_disclosure','mod',x])
    p=p.assign(ai_disclosure_x_ceo_duality=p.ai_disclosure*p.ceo_duality,ai_disclosure_x_high_process_innovation_disclosure=p.ai_disclosure*p.high_process_innovation_disclosure)
    cross(p,'Joint organization',['ai_disclosure','ai_disclosure_x_ceo_duality','ai_disclosure_x_high_process_innovation_disclosure','high_process_innovation_disclosure'])
    s=select_file('employer_size')
    for i in [0,1]:
        cross(s.loc[s.employment_above_p95.eq(i)],f'Size{i}',['ai_disclosure'])
    pd.DataFrame(result).to_csv(output/'estimates.csv',index=False)


if __name__ == '__main__':
    main()
