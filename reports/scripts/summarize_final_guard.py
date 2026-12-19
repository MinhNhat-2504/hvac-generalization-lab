"""Report complete paired triples only. Bootstrap entire buildings, never individual steps."""
import numpy as np
import run_final_guard_check as run

def summarize(arr):
    original,guard,hot=arr.reshape(-1,3).T
    tail=original>1.03*hot
    return dict(cases=len(original),original_tails=int(tail.sum()),guard_tails=int((guard>1.03*hot).sum()),
        avoided=int((tail & (guard<=1.03*hot)).sum()),added=int((~tail & (guard>1.03*hot)).sum()),
        pooled_pct=100*(guard.sum()/original.sum()-1),worst_vs_hot_pct=100*(guard/hot-1).max(),
        non_tail_pct=100*(guard[~tail].sum()/original[~tail].sum()-1) if (~tail).any() else None)

def sensitivity(a):
    assert a.shape==(6,3,3) and np.all(a>0)
    out=summarize(a)
    out['omit_one']=[summarize(np.delete(a,i,axis=0)) for i in range(6)]
    draws=np.random.default_rng(20261213).integers(0,6,(10000,6))
    pooled=a.sum(axis=1)[draws].sum(axis=1)
    out['cluster_percentiles_pct']=np.percentile(100*(pooled[:,1]/pooled[:,0]-1),[2.5,50,97.5]).tolist()
    return out

if __name__=='__main__':
    p=run.prepare()
    run.bind()
    cohort=run.read(run.OUT/'fresh_cohort.json')
    assert cohort['protocol_sha256']==run.sha(run.LOCK)
    cases=cohort['cases']
    buildings=list(dict.fromkeys(c['building'] for c in cases))
    assert len(buildings)==6 and [(c['building'],c['weather']) for c in cases]==[(b,w) for b in buildings for w in p['weather']]
    values=[]
    details=[]
    timings=[]
    for c in cases:
        rows=[run.engine.result('fresh',a,c) for a in p['arms']]
        if None in rows:continue
        for a,r in zip(p['arms'],rows):
            assert r['case']==c and r['arm']==a
            m=r['means']
            assert abs(m['loss']-m['comfort']-m['energy_carbon'])<1e-7
        values.append([r['means']['loss'] for r in rows])
        timings.extend(r['seconds'] for r in rows)
        original,guard,hot=values[-1]
        delta=100*(guard/original-1)
        comfort,energy=[100*(rows[1]['means'][k]-rows[0]['means'][k])/original
                        for k in ('comfort','energy_carbon')]
        assert abs(delta-comfort-energy)<0.002
        details.append(dict(building=c['building'],weather=c['weather'],original=original,
            guard=guard,hot=hot,delta_pct=delta,comfort_pp=comfort,energy_pp=energy,
            original_vs_hot=100*(original/hot-1),guard_vs_hot=100*(guard/hot-1)))
    result=dict(complete_pairs=len(values),buildings=buildings,protocol=run.sha(run.LOCK))
    if len(values)==18:
        result.update(sensitivity(np.array(values).reshape(6,3,3)))
    run.write(run.OUT/'paired_summary.json',result)
    if details:
        summary=summarize(np.array(values))
        lines=['# Kiểm chứng M1+R2', '',
            f'Đã đủ ba controller ở {len(details)}/18 ca. '+
            ('Kết quả tạm thời, chưa đại diện cho cả bộ.' if len(details)<18 else 'Đã đủ bộ.'),
            f"Chênh lệch tổng loss so với bản gốc {summary['pooled_pct']:+.3f}%. "
            f"Số ca vượt +3% so với Hot Loop Full giảm từ {summary['original_tails']} xuống {summary['guard_tails']}."
            if summary['original_tails']>summary['guard_tails'] else
            f"Chênh lệch tổng loss so với bản gốc {summary['pooled_pct']:+.3f}%. "
            f"Số ca vượt +3% so với Hot Loop Full của bản gốc và M1+R2 lần lượt là {summary['original_tails']} và {summary['guard_tails']}.",
            '', 'Hai cột đóng góp tính theo điểm phần trăm loss của bản gốc. Giá trị âm là cải thiện.',
            '', '| Tòa | Thời tiết | M1+R2 so với gốc | Comfort | Điện, gas và carbon | Gốc so với Hot Loop | M1+R2 so với Hot Loop |',
            '|---|---|---:|---:|---:|---:|---:|']
        lines.extend('| {building} | {weather} | {delta_pct:+.3f}% | {comfort_pp:+.3f} | {energy_pp:+.3f} | {original_vs_hot:+.3f}% | {guard_vs_hot:+.3f}% |'.format(**row) for row in details)
        groups={}
        for field in ('building','weather'):
            for name in sorted({r[field] for r in details}):
                groups[name]=[r for r in details if r[field]==name]
        groups['original_within_bound']=[r for r in details if r['original_vs_hot']<=3]
        groups['original_above_bound']=[r for r in details if r['original_vs_hot']>3]
        lines+=['','## Kiểm tra độ nhạy', '', 'Tỷ lệ tính từ tổng loss ghép cặp. Các nhóm có thể chưa đủ thời tiết hoặc tòa nhà. Hai nhóm cuối phân theo mức tăng của bản gốc so với Hot Loop Full.',
                '', '| Nhóm | Số ca | So với gốc | Comfort (điểm %) | Năng lượng và carbon (điểm %) | Khi bỏ nhóm |',
                '|---|---:|---:|---:|---:|---:|']
        sensitivity_rows={}
        for key,subset in groups.items():
            if not subset:continue
            base=sum(r['original'] for r in subset)
            change=100*(sum(r['guard'] for r in subset)/base-1)
            comfort=sum(r['original']*r['comfort_pp'] for r in subset)/base
            rest=[r for r in details if r not in subset]
            excluded=100*(sum(r['guard'] for r in rest)/sum(r['original'] for r in rest)-1) if rest else None
            sensitivity_rows[key]=dict(n=len(subset),delta_pct=change,comfort_pp=comfort,
                                       energy_pp=change-comfort,without_pct=excluded)
            label={'original_within_bound':'Gốc trong ngưỡng 3%','original_above_bound':'Gốc vượt 3%'}.get(key,key)
            omit='—' if excluded is None else f'{excluded:+.3f}%'
            lines.append(f'| {label} | {len(subset)} | {change:+.3f}% | {comfort:+.3f} | {change-comfort:+.3f} | {omit} |')
        run.write(run.OUT/'paired_details.json',dict(protocol=result['protocol'],cases=details,groups=sensitivity_rows,
            seconds_p50_p90=np.percentile(timings,[50,90]).tolist(),summary=summary))
        dest=run.OUT/'progress_vi.md'
        tmp=dest.with_suffix('.tmp')
        tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
        tmp.replace(dest)
    print(result)
