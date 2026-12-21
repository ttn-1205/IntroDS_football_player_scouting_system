"""Cross-check exported decisions and render the two validation leaders."""
from xml.etree import ElementTree
import numpy as np
import pandas as pd
from transfer_history import OUT
from transfer_eda import read

y,w=read()
assert y.arrival.lt(y.maturity).all() and y.maturity.max()<='2026-07-01'
assert w.groupby('event_id').size().eq(7).all()
p=pd.read_csv(OUT/'threshold_evaluation/predictions.csv')
models=pd.read_csv(OUT/'chronological_evaluation/models.csv')
test=models[models.stage=='test']
truth=y[(y.target=='T1') & (y.season==2025)].set_index('event_id')
assert len(test)==p.model.nunique()==15
for row in test.itertuples():
    model=row.model+(' default' if row.variant=='default' else '')
    part=p[p.model==model].set_index('event_id')
    assert part.index.is_unique and set(part.index)==set(truth.index)
    np.testing.assert_allclose(part.rating,truth.loc[part.index,'rating'])
    assert np.isclose((part.prediction-part.rating).abs().mean(),row.mae)
    a,b=part.rating>6.5,part.prediction>6.5
    counts=[sum(~a&~b),sum(~a&b),sum(a&~b),sum(a&b)]
    assert counts==[row.tn,row.fp,row.fn,row.tp]
    tn,fp,fn,tp=counts
    assert np.isclose(row.macro_f1,tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn))

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="570" font-family="Arial" fill="#193047">',
     '<rect width="100%" height="100%" fill="white"/>',
     '<text x="30" y="30" font-size="22" font-weight="bold">Early ratings at the new club · 2025/26</text>',
     '<text x="30" y="55">Each dot is one transfer. Orange indicates a wrong decision at 6.5. The diagonal shows perfect predictions.</text>']
for i,name in enumerate(['Ridge','KNN default']):
    d=p[p.model==name]
    left=70+490*i
    svg.append(f'<g transform="translate({left},100)"><text y="-12" font-weight="bold">{name} · {(d.prediction<=6.5).sum()} of {len(d)} rejected</text>')
    for v in np.arange(5.5,9.1,.5):
        t=(v-5.5)*110
        color='#374e62' if v==6.5 else '#dce4ea'
        svg.append(f'<path d="M{t} 0v385 M0 {385-t}h385" stroke="{color}"/><text x="{t}" y="406" text-anchor="middle">{v}</text><text x="-10" y="{390-t}" text-anchor="end">{v}</text>')
    svg.append('<path d="M0 385L385 0" stroke="#647380" stroke-dasharray="6 4"/>')
    for r in d.itertuples():
        color='#197878' if (r.rating>6.5)==(r.prediction>6.5) else '#d65a1c'
        svg.append(f'<circle cx="{(r.rating-5.5)*110}" cy="{(9-r.prediction)*110}" r="3" fill="{color}" opacity=".5"/>')
    svg.append('<text x="165" y="437">Observed</text><text transform="translate(-44 240) rotate(-90)">Predicted</text></g>')
(OUT/'threshold_evaluation/dispersion.svg').write_text(''.join(svg)+'</svg>',encoding='utf-8')
for path in OUT.rglob('*.svg'):
    ElementTree.parse(path)
print('Verified',len(p),'predictions, outcomes, MAE, confusion counts, macro F1 and SVG structure.')
