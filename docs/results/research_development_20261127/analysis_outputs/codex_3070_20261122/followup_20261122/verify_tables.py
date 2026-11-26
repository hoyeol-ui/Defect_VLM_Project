"""Check slide tables against source records and measure within-class Train distances."""
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

from audit import BASE, OUT, ROOT, read, digest, save
import numpy as np

deck = ROOT / '교수님_보고용_발표자료_20261120.pptx'
audit = read(OUT / 'independent_audit.json')
features = {}
table_checks = []
text_ns = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
with zipfile.ZipFile(deck) as ppt:
    count = sum(bool(re.fullmatch(r'ppt/slides/slide\d+\.xml', item)) for item in ppt.namelist())
    for slide, ds in [(22, 'GC10-DET'), (23, 'NEU-DET')]:
        dataset = audit[ds]
        feats = BASE / 'runs/features' / ds
        ids = read(feats / 'ids.json')
        index = read(BASE / 'data' / ds / 'index.json')
        pool = {item['id']: item for item in index['train']}
        gt = [{int(line.split()[0]) for line in (BASE / pool[i]['label']).read_text().splitlines() if line.strip()} for i in ids]
        vectors = np.load(feats / 'features.npy').astype(float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        features[ds] = {}
        for c, name in enumerate(index['names']):
            selected = [i for i, labels in enumerate(gt) if c in labels]
            z = vectors[selected]
            d = 1 - z @ z.T
            distances = d[np.triu_indices(len(z), 1)]
            np.fill_diagonal(d, np.inf)
            near = np.partition(d, 9, axis=1)[:, :10].mean(axis=1)
            features[ds][name] = dict(images=len(z), mean_pair_cos_distance=float(distances.mean()),
                                        mean_same_class_10nn=float(near.mean()))
        slide_root = ET.fromstring(ppt.read(f'ppt/slides/slide{slide}.xml'))
        source = {re.sub('[^a-z]', '', r['name']): r for r in dataset['classes']}
        for tr in slide_root.findall('.//a:tr', text_ns)[1:]:
            cells = [''.join(t.text or '' for t in tc.findall('.//a:t', text_ns)) for tc in tr.findall('a:tc', text_ns)]
            key = re.sub('[^a-z]', '', cells[0].lower())
            r = source[key]
            expected = [np.mean(r['random']), np.mean(r['ff']), r['delta_box'], r['ap'], r['nauc']]
            shown = [float(re.search(r'[-+]?\d+(?:\.\d+)?', cell.replace('−', '-')).group()) for cell in cells[1:]]
            ok = [bool(abs(a-b)<tol+1e-8) for a,b,tol in zip(expected,shown,[.05,.05,.05,.005,.005])]
            table_checks.append(dict(slide=slide, name=r['name'], table_values=shown, recalculated=[float(x) for x in expected], agree=ok))
pilot = ROOT / 'research_extensions/gc10_global_local_yolov8n_20261016_01/FINAL_SUMMARY.json'
baseline, variant = read(pilot)['comparison']
delta = variant['mAP50_95_percent'] - baseline['mAP50_95_percent']
rows = read(OUT / 'mask_results.json')['rows']
assert len(table_checks)==16 and all(all(x['agree']) for x in table_checks)
assert len(rows)==60 and all(x['original_tensor_exact'] for x in rows)
assert len(set((x['dataset'],x['id']) for x in rows))==60
save('crosschecks.json',dict(deck_sha=digest(deck), slide_count=count, columns=['R5 Random mean images','R5 FF mean images','delta boxes','delta R5 AP','delta nAULC'],tables=table_checks,within_class=features,historical_dev_delta_pp=delta))
print(count,len(table_checks),delta)
print(features['NEU-DET'])

