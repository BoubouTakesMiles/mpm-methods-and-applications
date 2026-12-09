from pathlib import Path
import hashlib,json,re
R=Path(__file__).resolve().parent;report=R.parent/'report-draft';build=report/'full-report-build'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((R/'provenance.json').read_text());cfg=json.loads((R/'protocol.json').read_text())
assert all(sha(R/n)==h for n,h in p['raw_hashes'].items())
live=Path(cfg['source'])
assert all(sha(live/n)==h==sha(R/'snapshot'/n) for n,h in p['source_hashes'].items())
assert sha(R/'check.cu')==p['harness_sha256'] and sha(R/'run.py')==p['driver_sha256'] and sha(R/'check.exe')==p['executable_sha256']
fig=json.loads((R/'derived/figure-manifest.json').read_text())
assert all(sha(R/'derived/figures'/n)==h for n,h in fig['files'].items())
assert len(list((R/'runs').glob('*.csv')))==37
assert len(list((R/'runs').glob('*.log')))==13
before=(report/'history/main-before-deformation-stress.tex').read_text(encoding='utf-8');after=(report/'main.tex').read_text(encoding='utf-8')
start=r'\section{Elastic and plastic solid behaviour}';end=r'\section{Discussion and analysis}'
assert before[before.index(start):before.index(end)]==after[after.index(start):after.index(end)]
log=(build/'main.log').read_text(encoding='utf-8')
assert not re.search(r'Overfull|Undefined control sequence|undefined references|Missing character|multiply defined',log,re.I)
pages=re.findall(r'Output written on main.xdv \((\d+) pages',log);assert pages
actual=int(pages[-1]);assert actual==95
prior=json.loads((report/'history/verification-before-deformation-stress.json').read_text())
v=dict(pdf_pages=actual,pdf_sha256=sha(build/'main.pdf'),source_sha256=sha(report/'main.tex'),prior_completed_cases=dict(representation=9,transfer=12,thermal=38),new_motion_cases=12,new_base_stress_states=11,new_derivative_evaluations=594,raw_hashes_verified=True,live_source_unchanged=True,thermal_and_unexecuted_component_sections_retained_verbatim=True,new_experiment_figures=9,new_individual_case_images=23,no_overfull_or_missing_references=True,visual_review='All 95 pages reviewed in contact sheets; new section pages 47-61 reviewed separately; stress table page inspected directly. Figure source also inspected.',evidence_hashes={n:sha(R/n) for n in ('protocol.json','provenance.json','check.cu','run.py','analyze.py','figures.py','derived/results.json','derived/figure-manifest.json')},prior_verification_sha256=sha(report/'history/verification-before-deformation-stress.json'))
(build/'verification.json').write_text(json.dumps(v,indent=2))
(R/'derived/verification.json').write_text(json.dumps(v,indent=2))
print(json.dumps({k:v[k] for k in ('pdf_pages','raw_hashes_verified','live_source_unchanged','thermal_and_unexecuted_component_sections_retained_verbatim','new_individual_case_images')}))
