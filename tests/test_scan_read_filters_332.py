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


# ------------------------------------------------------------------ A-H5: the file's legacy frame in the gate
def _legacy_reverse(tmp_path, header_co=('fiberhmm:coord=molecular',), pg=None):
    header = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': 'chr1', 'LN': 10_000}], 'CO': list(header_co)}
    if pg:
        header['PG'] = pg
    path = tmp_path / 'legacy.bam'
    with pysam.AlignmentFile(str(path), 'wb', header=header) as out:
        a = pysam.AlignedSegment(out.header)
        a.query_name, a.flag, a.reference_id, a.reference_start = 'r', 16, 0, 100
        a.mapping_quality = 60
        a.cigarstring = '200S800M'
        a.query_sequence = 'A' * 1000
        a.set_tag('ns', array.array('I', [10, 400]))
        a.set_tag('nl', array.array('I', [147, 147]))
        out.write(a)
    pysam.index(str(path))
    return str(path)


def test_gate_counts_legacy_calls_in_the_files_frame(tmp_path):
    """A reverse 200S800M record of a coord=molecular file: its ns [10, 400] are molecular, so both footprints
    place in the aligned part (the read track draws two). 3.3.1 used the per-record rule (no MA section: SEQ
    frame) and counted one, dropping the record at Min footprints 2."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _legacy_reverse(tmp_path)
    read = _records(path)['r']
    gate = record_gate({'min_footprints': 2}, [path])
    assert gate.keeps(read)
    assert not record_gate({'min_footprints': 3}, [path]).keeps(read)
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, 'chr1', 0, 10_000, row_rule='records', record_gate=gate)
    assert len(rows) == 1 and sum(1 for iv in rows[0]['intervals'] if iv[2] > 0) == 2


def test_gate_keeps_the_per_record_rule_when_the_file_declares_no_frame(tmp_path):
    from fiberhmm.scan.read_filters import footprint_call_count, ma_group_frame_of_read
    from fiberhmm.scan.peaks_reads import legacy_frame
    path = _legacy_reverse(tmp_path, header_co=())
    read = _records(path)['r']
    assert legacy_frame(read.header) == (False, True)                  # unknown: the per-record fallback
    frame = ma_group_frame_of_read(read)
    assert footprint_call_count(read, frame, legacy_frame(read.header)) == footprint_call_count(read, frame)
