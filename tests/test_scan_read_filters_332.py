"""FiberHMM 3.3.2: the audit-63 fixes to the scan read policy (opt-in keys, per-file frames, gated rows, empty
calibrations, consensus provenance). Every default stays 3.3.1's (test_scan_read_filters.test_defaults_equal_331)."""
from __future__ import annotations

import array
import json
import sys
from pathlib import Path

import pytest

pysam = pytest.importorskip('pysam')

sys.path.insert(0, str(Path(__file__).parent))
from test_scan_read_filters import _records, write_golden_bam  # noqa: E402

from fiberhmm.scan.reads import passes, record_gate, resolve_read_policy  # noqa: E402

REGION = dict(chrom='chr1', start=500, end=5000)


@pytest.fixture(scope='module')
def edge(tmp_path_factory):
    """The DddA locus with a duplicate (m9/9001), a plain QC-fail record (m9/9002), a supplementary and a reverse
    soft-clipped legacy record (tests/golden331.write_edge_bams)."""
    from golden331 import write_edge_bams
    from fiberhmm.scan.testing import write_daf_locus_bam
    d = tmp_path_factory.mktemp('edge')
    (first, second), ma = write_edge_bams(write_daf_locus_bam(d / 'locus.bam'), d)
    return dict(first=first, second=second, ma=ma)


# ------------------------------------------------------------------ B-H2: plain QC-fail, opt-in
def test_qcfail_key_is_opt_in_and_spares_marked_chimeras(tmp_path):
    from fiberhmm.inference.chimeras import CHIMERA_REASON, CHIMERA_TAG
    path = write_golden_bam(tmp_path / 'q.bam', [('plain_qcfail', 0x200, '1000M', {}),
                                                  ('marked', 0x200, '1000M', {CHIMERA_TAG: CHIMERA_REASON})])
    recs = _records(path)
    default = resolve_read_policy({})['filters']
    assert 'qcfail' not in default and 'consensus_duplicates' not in default       # absent: 3.3.1's policy
    assert resolve_read_policy({'filters': {'qcfail': 'include', 'consensus_duplicates': 'include'}}) \
        == resolve_read_policy({})
    assert passes(recs['plain_qcfail'], default)                                    # 3.3.1: plain 0x200 passes
    strict = resolve_read_policy({'filters': {'qcfail': 'exclude'}})['filters']
    assert not passes(recs['plain_qcfail'], strict)
    assert not passes(recs['marked'], strict)                                       # chimeras: exclude (default)
    shown = resolve_read_policy({'filters': {'qcfail': 'exclude', 'chimeras': 'include'}})['filters']
    assert passes(recs['marked'], shown) and not passes(recs['plain_qcfail'], shown)
    with pytest.raises(ValueError, match='qcfail'):
        resolve_read_policy({'filters': {'qcfail': 'hide'}})


def test_qcfail_reaches_peaks_rows_and_the_survey(edge):
    from fiberhmm.scan.peaks_reads import compact_rows
    gate = record_gate({'qcfail': 'exclude'}, [edge['first']])
    with pysam.AlignmentFile(edge['first']) as bam:
        every = {r['id'] for r in compact_rows(bam, 'chr1', 500, 5000, row_rule='records')}
    with pysam.AlignmentFile(edge['first']) as bam:
        some = {r['id'] for r in compact_rows(bam, 'chr1', 500, 5000, row_rule='records', record_gate=gate)}
    assert 'm9/9002/ccs' in every and every - some == {'m9/9002/ccs'}


# ------------------------------------------------------------------ B-H8: duplicates in the consensus loaders, opt-in
def test_consensus_duplicates_key_is_opt_in(edge):
    from fiberhmm.inference.consensus.bam import load_bam_payload
    from fiberhmm.inference.consensus.loader_sampling import scan
    ds = [dict(dataset_id='x', paths=[edge['first']])]

    def raw(payload):          # the edge copies collapse into their DddA originals: count the loaded reads
        return sum(s['evidence_units']['raw_reads'] for s in payload['strata'])
    every = raw(load_bam_payload(ds, REGION))
    dups = raw(load_bam_payload(ds, REGION, record_gate=record_gate({'consensus_duplicates': 'exclude'},
                                                                    [edge['first']])))
    both = raw(load_bam_payload(ds, REGION, record_gate=record_gate({'consensus_duplicates': 'exclude',
                                                                     'qcfail': 'exclude'}, [edge['first']])))
    assert (every - dups, dups - both) == (1, 1)                   # 3.3.1 (no key): the loaders admit both
    _seen, rows = scan([edge['first']], REGION, 0)
    _seen, gated = scan([edge['first']], REGION, 0,
                        record_gate({'consensus_duplicates': 'exclude', 'qcfail': 'exclude'}, [edge['first']]))
    assert {r[0] for r in rows} - {r[0] for r in gated} == {'m9/9001/ccs', 'm9/9002/ccs'}


def test_consensus_duplicates_cannot_contradict_duplicates():
    with pytest.raises(ValueError, match='contradicts'):
        resolve_read_policy({'filters': {'consensus_duplicates': 'exclude', 'duplicates': 'include'}})
    assert resolve_read_policy({'filters': {'consensus_duplicates': 'exclude'}})['filters']['consensus_duplicates'] \
        == 'exclude'


def test_new_keys_reach_fp_and_nfr_in_a_scan(edge, tmp_path):
    """fp and nfr load through the consensus loader: the scan's policy keys reach it (and the scan key)."""
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)

    def scan(name, filters=None):
        out = tmp_path / name
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, modules=['fp'], out=out, annotate=False,
                  read_policy={'filters': filters} if filters else None, cores=1)
        return json.loads((out / 'manifest.json').read_text())
    a = scan('a')
    b = scan('b', {'qcfail': 'exclude', 'consensus_duplicates': 'exclude'})
    assert a['scan_id'] != b['scan_id']
    assert b['read_policy']['filters']['qcfail'] == 'exclude'
    assert 'qcfail' not in a['read_policy']['filters']
