"""Generate completed pressure-screen facts for the paper, never run rollouts."""
from pathlib import Path
import run_round2_pressure_refine as c
from summarize_round2_two_track import validate_means


if __name__=='__main__':
    p=c.prepare();review=c.review('screen');assert review['complete'] and not review['passed']
    provenance={}
    for row in p['screen']:
        receipt=c.result('screen','candidate',row['case']);validate_means(receipt['means'])
        file=c.folder('screen','candidate',row['case'])/'summary.json'
        provenance[file.relative_to(c.ROOT).as_posix()]=c.io.sha(file)
    assert len(provenance)==4 and all(row['vs_r2_pct']<0 for row in review['cases'])
    paper=c.ROOT/'reports/paper_round2_release_audit';value=review['pooled_vs_r2_pct']
    (paper/'pressure_macros.tex').write_text('% Completed exposed pressure-grid screen.\n\\newcommand{\\PressurePooled}{'+f'{value:+.3f}'+'}\n',encoding='utf-8')
    c.io.write(paper/'pressure_evidence.json',dict(protocol_sha256=c.io.sha(c.OUT/'protocol.json'),
        pooled_vs_r2_pct=value,review=review,provenance=provenance,source_sha256=c.io.sha(Path(__file__))))
    print('Verified four receipts; pooled',value)
