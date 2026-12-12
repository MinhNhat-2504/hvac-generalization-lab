"""Publish audited descriptive diagnosis, retaining confirmation failure."""
from analyze_round2_structural_fp import OUT,PARENT,REPO,read,sha,write

def main():
    r=read(OUT/'review.json');a=read(OUT/'independent_audit.json')
    assert a['review_sha256']==sha(OUT/'review.json')
    f=r['false_positives'][0];s=r['states'][0]
    lines=['# Structural-response false positives: retrospective diagnosis','',
           r['scope'],'',
           'The frozen confirmation remains FAILED. Primary TP45/FN0/FP4/TN64; specificity64/68=94.1176%, versus100% for frozen nearest. Its5.8824 percentage-point drop exceeds the locked5-point allowance. No gate, label, model, original source, cohort or prediction receipt is changed.','',
           '## Concentration and observed mechanism','',
           f"All four false positives share {s['case']}@{s['origin']}, {s['window']}, {s['vav']}. They are four dependent doses at ONE state, not four independent failures. Comfort mode changed at1440, headcount0->1 at1441. Reference valve={f['public_raw'][1]:.9f}; all positive requests are delivered.", '',
           '| Requested increase | Delivered valve | Public max difference K | Physical max difference K | Coil max difference W |',
           '|---:|---:|---:|---:|---:|']
    for d in r['false_positives']:
        lines.append(f"| {d['id'].split('@')[-1]} | {d['candidate']:.9f} | {max(map(abs,d['public_curve_K'])):.9g} | {max(map(abs,d['physical_curve_K'])):.9g} | {max(map(abs,d['coil_curve_W'])):.9g} |")
    lo,hi=s['first_step_plateau_bracket']
    lines+=['',
        'The target public temperature is identical at all six5–30min age-aligned horizons. Its physical temperature and heat are exactly identical at all seven saved steps (up to35min). All target flow/SAT/water/heat telemetry matches reference except valve command. This excludes mere public rounding or a sub1e-4K target response over the recorded horizon; it does not exclude an effect after that horizon.', '',
        'The reconstructed reference discharge supply+heat/(1.2*1006*flow) is308.15K at every recorded step, agreeing with the frozen VAV discharge cap in vav.py. All four negative doses respond. The first-step observed plateau onset is bracketed by a responding lower valve and saturated reference: '+f'({lo:.9f}, {hi:.9f}]'+'. This is local privileged branch evidence, not an identified global/public saturation threshold.','',
        '## Public proxy versus private diagnostic substitutions','',
        f"Public supply proxy={f['public_raw'][2]:.9f}K; private first-step supply={f['reference_private_first']['supply_K']:.9f}K (bias+{f['reference_public_supply_bias_K']:.9f}K). Public flow equals first-step delivered flow and the public water value equals entering water at this checkpoint.", '',
        f"The fixed proxy puts turnover at{f['substitutions']['public']['turnover']:.9f}, above reference{hi:.9f}, so it predicts remaining positive headroom. Substituting actual SAT moves turnover to{f['substitutions']['flow+sat+water']['turnover']:.9f}, farther above reference. Private substitutions therefore do not explain away this classification mismatch.", '',
        '| First-step diagnostic substitution | TP | FN | FP | TN |','|---|---:|---:|---:|---:|']
    for name,c in r['substitution_confusions'].items():lines.append('| '+name+' | '+' | '.join(str(c[n]) for n in ('tp','fn','fp','tn'))+' |')
    alpha=s['private_unsaturated_effective_alpha']
    lines+=['',
        f"First-step unsaturated closing branches give the same local diagnostic heat/(air_capacity*valve*sqrt(pressure)*water_air_gap) ratio, range[{min(alpha):.12f}, {max(alpha):.12f}], versus fixed proxy alpha0.1. The local ~3.88% scale mismatch is enough to place the reference on opposite sides of the cap. This ratio is computed from private coil heat AFTER outcomes; it is neither a public-input estimate nor a replacement fitted coefficient. Do not transplant0.1038767 into a controller or call the evaluated cohort fresh again.", '',
        '## Decision and next evidence','',
        'Retain all four errors and failed qualification. No model, thresholds, gain or controller is changed. A future design should represent uncertainty in public-command headroom/scale and preserve asymmetric responding closures; it must avoid state/weather blacklists and cannot assume that accurate SAT alone fixes the boundary. Any fit uses an explicitly developmental budget followed by a separately frozen new-building test. This task opens no rollout and exports no notebook.', '',
        '## Verification','',
        'Three unit tests pass. A separate scalar auditor verifies all113dose labels/curves, all8post-outcome input substitutions, four exact-flat private traces, the discharge cap, local bracket/ratio, public history and immutable input/source hashes. Existing parent fullbranch/RNG/native/sham/isolation audit remains in force. No new simulation step or learner update.','',
        'Review SHA256: '+sha(OUT/'review.json'), 'Independent audit SHA256: '+sha(OUT/'independent_audit.json')]
    (REPO/'reports/ROUND2_STRUCTURAL_FALSE_POSITIVES_20261205.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'report_summary.json',dict(status='complete_verified',review_sha256=sha(OUT/'review.json'),audit_sha256=sha(OUT/'independent_audit.json'),source_sha256=sha(__file__),no_fit=True,no_rollout=True,no_controller=True))
    print('STRUCTURAL_FP_REPORT_COMPLETE')

if __name__=='__main__':main()
