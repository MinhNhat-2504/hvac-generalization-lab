"""Audit completed joint-dispatch receipts and generate paper facts; no rollouts."""
from pathlib import Path
import run_round2_joint_dispatch as c
from summarize_round2_two_track import validate_means


def main():
    protocol = c.prepare()
    review = c.review('screen')
    assert review['complete'] and not review['passed']
    rows, provenance = [], {}
    for item in protocol['screen']:
        path = c.folder('screen', 'candidate', item['case']) / 'summary.json'
        receipt = c.result('screen', 'candidate', item['case'])
        assert receipt['steps'] == 8640
        validate_means(receipt['means'])
        baseline_path = c.ROOT / item['metered_r2']['path']
        assert c.io.sha(baseline_path) == item['metered_r2']['sha256']
        baseline = c.io.read(baseline_path)
        denom = baseline['means']['loss'] * 8640
        hourly = []
        for hour in sorted(set(receipt['by_hour']) | set(baseline['by_hour'])):
            new, old = receipt['by_hour'].get(hour, {}), baseline['by_hour'].get(hour, {})
            hourly.append(dict(hour=hour,
                same_step_count=new.get('steps', 0) == old.get('steps', 0),
                loss_delta_pp=100*(new.get('loss', 0)-old.get('loss', 0))/denom,
                comfort_delta_pp=100*(new.get('comfort', 0)-old.get('comfort', 0))/denom))
        expected = 100*(receipt['means']['loss']/baseline['means']['loss']-1)
        assert abs(sum(h['loss_delta_pp'] for h in hourly)-expected) < 1e-6
        row = dict(case=item['case'], joint_stats=receipt['joint_stats'],
                   vs_r2_pct=expected, hourly=hourly,
                   largest_loss_increases=sorted(hourly, key=lambda h:h['loss_delta_pp'], reverse=True)[:5])
        rows.append(row)
        provenance[path.relative_to(c.ROOT).as_posix()] = c.io.sha(path)
        provenance[baseline_path.relative_to(c.ROOT).as_posix()] = c.io.sha(baseline_path)
    active = sum(r['joint_stats']['active_calls'] for r in rows)
    chosen = sum(r['joint_stats']['hard_catalog_chosen'] for r in rows)
    result = dict(review=review, cases=rows, active_calls=active, hard_catalog_chosen=chosen,
        provenance=provenance, protocol_sha256=c.io.sha(c.OUT/'protocol.json'),
        source_sha256=c.io.sha(Path(__file__)),
        caveat='Hour-bin differences describe trajectories, not isolated causal effects. Exposed cases only.')
    c.io.write(c.OUT/'analysis/completed_diagnosis.json', result)
    lines = ['# Completed joint-dispatch diagnosis', '',
        f'Pooled change: {review["pooled_vs_r2_pct"]:+.6f}%; gate rejected.',
        f'Active repriced calls: {active}; hard-band allocation selected: {chosen}.',
        'No regression/fresh/ablation expansion. No controller promoted.', '',
        'Hourly differences include downstream state effects; they are not causal attribution.']
    for row in rows:
        lines += ['', f'## {row["case"]["building"]} / {row["case"]["weather"]}',
            f'Total change {row["vs_r2_pct"]:+.6f}%; stats {row["joint_stats"]}',
            '| Hour bin | Loss delta (pp of baseline episode) | Comfort delta (pp) | Equal bin counts |',
            '|---|---:|---:|---|']
        lines += [f'| {h["hour"]} | {h["loss_delta_pp"]:+.6f} | {h["comfort_delta_pp"]:+.6f} | {h["same_step_count"]} |'
                  for h in row['largest_loss_increases']]
    lines += ['', '## Decision',
        'Keep M1+R2. The extra airflow catalog was not exercised if its selected count is zero; synthetic feasibility is insufficient.',
        'Do not spend another rollout on a wider catalog before checking which distinct feasible actions can actually change dispatch on stored public states.',
        'Repricing the reserve margin alone is not established as a useful energy lever.']
    (c.OUT/'analysis/completed_diagnosis.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    paper=c.ROOT/'reports/paper_round2_release_audit'
    (paper/'joint_macros.tex').write_text('% Four complete exposed screen receipts.\n'
        +'\\newcommand{\\JointPooled}{'+f'{review["pooled_vs_r2_pct"]:+.3f}'+'}\n'
        +'\\newcommand{\\JointWorst}{'+f'{review["worst_vs_r2_pct"]:+.3f}'+'}\n'
        +'\\newcommand{\\JointCatalogChosen}{'+str(chosen)+'}\n',encoding='utf-8')
    c.io.write(paper/'joint_evidence.json',result)
    print(dict(pooled=review['pooled_vs_r2_pct'], active=active, hard_catalog_chosen=chosen))


if __name__ == '__main__':
    main()
