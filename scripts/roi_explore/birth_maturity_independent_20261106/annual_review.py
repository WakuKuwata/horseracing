"""Zero-scoring witness for already audited full-year2026 replay metadata."""
from common import OWN,OUT,sha,read,write,begin,close,failure
from metrics_oracle import compare


def main():
    author_path=OUT/'replay-report.json';audit_path=OWN/'full/result.json'
    dest,bindings,started=begin('replay-annual-review',[author_path,audit_path,OWN/'full/output-sha256.json'])
    try:
        author=read(author_path);audit=read(audit_path)
        assert audit['status']=='PASS' and audit['replay_2026_accuracy_equals_aggregate_verified']
        assert audit['frozen']['replay_sha256']==sha(author_path)
        reports={}
        for cohort,rows in [('judged389',5254),('nearpost21',265)]:
            a=author['cohorts'][cohort];i=audit['replays'][cohort]
            assert set(a['accuracy_by_year'])=={'2026'}
            compare(i['accuracy'],a['accuracy'],tol=1e-11)
            compare(i['accuracy'],a['accuracy_by_year']['2026'],tol=1e-11)
            for policy in ['budget1000','flat100']:
                assert set(i['policies'][policy]['by_year'])=={'2026'}
                compare(i['policies'][policy]['arms'],a['policies'][policy]['by_year']['2026'],tol=1e-6)
            assert audit['native_replay'][cohort]['rows']==rows
            reports[cohort]={'rows':rows,'years':[2026],'independent_aggregate_equals_saved_annual':True,
                'author_aggregate_equals_author_annual':True,'independent_policy_arms_equal_saved_annual':True}
        close(dest,bindings,started,{'cohorts':reports,'new_bootstrap_runs':0,
            'frozen':{'replay_sha256':sha(author_path),'independent_full_sha256':sha(audit_path)}})
    except BaseException as error:
        failure(dest,started,error)
        raise

if __name__=='__main__':main()
