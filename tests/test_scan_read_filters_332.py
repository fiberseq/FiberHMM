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


# ------------------------------------------------------------------ A-H6: a quality-emptied row measures nothing
def _ma(length, **groups):
    from test_scan_read_filters import _ma as ma
    return ma(length, **groups)


NQ100 = {'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}]}


def test_quality_emptied_supplementary_gives_no_row(tmp_path):
    """A supplementary 1000M record whose only footprint (nq 20) the nq gate removes: the read track draws no row.
    3.3.1's explicit-evidence fallback made it one accessible tile over the whole read."""
    from fiberhmm.scan.peaks_reads import compact_rows
    tags = {'MA': '1000;nuc.Q:401-200', 'AQ': [20]}
    path = write_golden_bam(tmp_path / 's.bam', [('supp', 0x800, '1000M', tags), ('prim', 0, '1000M', tags)])
    gate = record_gate(NQ100, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = {r['id']: r['intervals'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records',
                                                              record_gate=gate)}
    assert 'supp' not in rows and 'prim' not in rows
    with pysam.AlignmentFile(path) as bam:
        ungated = {r['id'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records')}
    assert {'supp', 'prim'} <= ungated                                 # no gate: 3.3.1's rows


def _bam(path, records, header=None):
    """A BAM of only ``records``: (name, flag, cigar, start, tags)."""
    from test_scan_read_filters import HEADER
    header = json.loads(json.dumps(header or HEADER))
    with pysam.AlignmentFile(str(path) + '.u.bam', 'wb', header=header) as out:
        for name, flag, cigar, start, tags in records:
            a = pysam.AlignedSegment(out.header)
            a.query_name, a.flag, a.reference_id, a.reference_start = name, flag, 0, start
            tags = dict(tags)
            a.mapping_quality, a.cigarstring = tags.pop('_mapq', 60), cigar
            n = a.infer_query_length()
            a.query_sequence = ('ACGT' * (n // 4 + 1))[:n]
            for tag, value in tags.items():
                if tag in ('AQ', 'nq', 'aq', 'Aq') and isinstance(value, list):
                    a.set_tag(tag, array.array('B', value))
                elif isinstance(value, list):
                    a.set_tag(tag, array.array('I', value))
                else:
                    a.set_tag(tag, value)
            out.write(a)
    pysam.sort('-o', str(path), str(path) + '.u.bam')
    pysam.index(str(path))
    return str(path)


def test_quality_emptied_record_adds_no_callable_coverage(tmp_path):
    """3.3.1's survey counted the record's original annotations: callable [100, 1100) at callable_min 1."""
    from fiberhmm.scan.reads import unit_survey
    from fiberhmm.scan.types import Dataset
    from fiberhmm.scan.units import plan
    path = _bam(tmp_path / 'p.bam', [('prim', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200', 'AQ': [20]})])
    unit = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)[0][0]
    ds = [Dataset('x', 0, 'hia5-pacbio', (path,), ())]

    def runs(policy):
        return unit_survey(ds, unit, dict(resolve_read_policy(policy), callable_min_molecules=1))['callable']['x']
    assert runs({}) == [[100, 1100]]
    assert runs({'filters': NQ100}) == []


# ------------------------------------------------------------------ A-M4: a filtered-empty calibration is no data
def test_filtered_empty_nuc_calibration_is_no_data_and_the_scan_finishes(tmp_path, edge):
    """Min footprints 1000 (and plain QC-fail records out: they are exempt from Min footprints) leaves nuc nothing
    to calibrate on: 3.3.1 raised and the joint scan failed; now nuc records the dataset as no data and peaks still
    runs."""
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    out = tmp_path / 'scan'
    run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, modules=['peaks', 'nuc'], out=out,
              annotate=False, read_policy={'filters': {'min_footprints': 1000, 'qcfail': 'exclude'}}, cores=1)
    cal = json.loads((out / 'nuc' / 'extra' / 'calibration.json').read_text())
    assert 'x' in cal['no_data'] and 'x' not in cal['datasets']
    assert (out / 'peaks' / 'values.tsv.bgz').is_file()
    status = json.loads((out / 'manifest.json').read_text())['status']
    assert status['units_done'] == 3 and status['seams_open'] == 0


def test_unfiltered_empty_nuc_calibration_still_stops(tmp_path):
    """Without read-track filters an empty dataset is not a filter outcome: 3.3.1's error stands."""
    from fiberhmm.scan import plan, run_units
    path = _bam(tmp_path / 'u.bam', [('u', 0, '1000M', 100, {})])
    units = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)
    with pytest.raises(Exception, match='no records passing'):
        run_units([{'dataset_id': 'x', 'paths': [path]}], units, modules=['nuc'], out=tmp_path / 'scan',
                  annotate=False, cores=1)


def test_wildcard_gate_on_another_name_needs_no_fire_verdict(tmp_path):
    """Two same-header files differing in FIRE verdict: a */tq gate acts the same on both, so it is not refused
    (3.3.1 refused it); a fire/aq gate still is."""
    from test_scan_read_filters import test_files_sharing_a_header_but_not_a_fire_verdict_are_refused as base
    base(tmp_path)                                               # fire/aq: refused without the file (unchanged)
    a, b = str(tmp_path / 'a.bam'), str(tmp_path / 'b.bam')
    gate = record_gate({'quality': [{'layer': '*', 'quality_name': 'tq', 'min_value': 100}]}, [a, b])
    assert not gate.needs_fire_verdict()
    gate.transform(_records(b)['p'])                             # no ValueError


# ------------------------------------------------------------------ A-H8: the MA every reader reads under a gate
def test_unusable_ma_gives_way_to_ma_beside_it_in_peaks_and_modules(tmp_path):
    from fiberhmm.scan.peaks_reads import compact_rows
    ma = '1000;nuc.Q:101-147,301-147,501-147'
    path = _bam(tmp_path / 'm.bam', [('r', 0, '1000M', 100, {'MA': 'invalid', 'Ma': ma, 'Aq': [200, 20, 200]})])
    gate = record_gate({'min_footprints': 2, **NQ100}, [path])
    read = _records(path)['r']
    assert gate.keeps(read)                                      # the gate counts Ma's calls
    gate.transform(read, path)
    assert not read.has_tag('MA') and read.get_tag('Ma') == '1000;nuc.Q:101-147,501-147'
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate)
    sizes = sorted(iv[2] for iv in rows[0]['intervals'] if iv[2] > 0)
    assert sizes == [147, 147]                                   # 3.3.1: one full-width accessible tile
    with pysam.AlignmentFile(path) as bam:                       # no gate: 3.3.1's reading
        assert [iv[2] for iv in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records')[0]['intervals']] == [0]


def test_incompatible_repeated_section_is_dropped_with_its_bytes(tmp_path):
    """MA=1000;nuc+Q:101-147;nuc-QQQ:301-147: the read track and the gate read only the first nuc spec; the second
    section (and its three AQ bytes) no longer reaches nuc/NFR."""
    path = _bam(tmp_path / 'i.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc+Q:101-147;nuc-QQQ:301-147;tf+Q:601-20',
                                                             'AQ': [200, 20, 200, 200, 150], 'AN': 'a,b,c'})])
    read = _records(path)['r']
    record_gate(NQ100, [path]).transform(read, path)
    assert read.get_tag('MA') == '1000;nuc+Q:101-147;tf+Q:601-20'
    assert list(read.get_tag('AQ')) == [200, 150] and read.get_tag('AN') == 'a,c'


# ------------------------------------------------------------------ A-H13: the FIRE header map is published whole
def test_fire_header_map_is_built_under_a_lock(tmp_path, monkeypatch):
    import threading
    import time
    from test_scan_read_filters import test_files_sharing_a_header_but_not_a_fire_verdict_are_refused as base
    base(tmp_path)
    a = str(tmp_path / 'a.bam')
    gate = record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 231}]}, [a])
    header = _records(a)['f'].header
    real = pysam.AlignmentFile
    entered = threading.Event()

    def slow(*args, **kw):
        entered.set()
        time.sleep(0.3)
        return real(*args, **kw)
    monkeypatch.setattr(pysam, 'AlignmentFile', slow)
    got = {}
    t1 = threading.Thread(target=lambda: got.setdefault('first', gate._fire_file(header)))
    t1.start()
    entered.wait(5)
    got['second'] = gate._fire_file(header)                      # 3.3.1: read the half-built map, cached False
    t1.join()
    assert got['first'] is True and got['second'] is True


# ------------------------------------------------------------------ A-M2: the peaks receipt's quality floor
def test_peaks_load_policy_reports_the_effective_quality_floor(tmp_path, edge):
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)

    def receipt(name, filters):
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, modules=['peaks'], out=tmp_path / name,
                  annotate=False, read_policy={'filters': filters} if filters else None, cores=1)
        return json.loads((tmp_path / name / 'manifest.json').read_text())['modules']['peaks']['load_policy']
    assert receipt('a', None)['min_fp_quality'] == 0
    assert receipt('b', {'min_fp_quality': 175})['min_fp_quality'] == 175       # 3.3.1: 0


# ------------------------------------------------------------------ A-M5: one signal decoder
def test_signal_bam_status_conflict_voids_structure():
    from fiberhmm.scan.signal import keeps, validate_spec
    r = pysam.AlignedSegment()
    r.set_tag('bg', 1)
    r.set_tag('me', json.dumps({'schema': 5, 'signal_status': 'detectable',
                                'structure': {'status': 'supported', 'score': 2.5}}))
    flt = validate_spec(dict(input_type='signal-bam', signal_filters={'requireStructure': True}))
    assert keeps(r, flt) is False                                # 3.3.1: True (structure kept after the conflict)


# ------------------------------------------------------------------ A-L2: malformed layers are refused
def test_quality_layer_types(tmp_path):
    for layer in (None, ''):
        f = resolve_read_policy({'filters': {'quality': [{'layer': layer, 'quality_name': 'nq', 'min_value': 9}]}})
        assert f['filters']['quality'][0]['layer'] == '*'
    for layer in ([], 0, False, {}):
        with pytest.raises(ValueError, match='layer'):
            resolve_read_policy({'filters': {'quality': [{'layer': layer, 'quality_name': 'nq', 'min_value': 9}]}})


# ------------------------------------------------------------------ A-H10: calibration filters before it deduplicates
def test_calibration_population_filters_before_deduplicating(tmp_path):
    """Two records share (QNAME, FLAG, contig, start); the filter rejects the first in file order. 3.3.1 kept the
    first, dropped it, and lost the molecule; filtering first keeps the second."""
    from fiberhmm.nuc.thinning import _record_iter
    path = _bam(tmp_path / 't.bam', [('m', 0, '1000M', 100, {'MA': '1000;nuc.:101-147', 'XX': 'bad'}),
                                     ('m', 0, '1000M', 100, {'MA': '1000;nuc.:101-147,301-147', 'XX': 'ok'})])
    regions = [('chrT', 0, 20_000), ('chrT', 50, 2_000)]           # overlapping fetches: the dedup's reason
    keep = (lambda r: r.get_tag('XX') == 'ok')
    with pysam.AlignmentFile(path) as bam:
        assert [r.get_tag('XX') for r in _record_iter(bam, regions)] == ['bad']
    with pysam.AlignmentFile(path) as bam:
        assert [r.get_tag('XX') for r in _record_iter(bam, regions) if keep(r)] == []        # 3.3.1
    with pysam.AlignmentFile(path) as bam:
        assert [r.get_tag('XX') for r in _record_iter(bam, regions, keep)] == ['ok']


# ------------------------------------------------------------------ A-H1: replay per file
def test_replay_uses_each_files_own_alignment(tmp_path):
    """Identical records in a FIRE file and a non-FIRE file of one dataset, under a fire/aq gate (whose transform
    depends on the file). 3.3.1 replayed both units from the first file's alignment: FIRE file first, a recall
    failure; the other order, the FIRE molecule took the other file's MSPs."""
    from fiberhmm.inference.consensus.bam import load_bam_payload
    src = Path(__file__).parent / 'fixtures' / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.6.2_fire.bam'
    with pysam.AlignmentFile(str(src)) as b:
        header = b.header.to_dict()
        records = [r.to_string() for r in b.fetch(until_eof=True)]

    def write(path, hdr):
        with pysam.AlignmentFile(str(path), 'wb', header=hdr) as out:
            for text in records:
                out.write(pysam.AlignedSegment.fromstring(text, out.header))
        pysam.index(str(path))
        return str(path)
    fire = write(tmp_path / 'fire.bam', header)
    plain = write(tmp_path / 'plain.bam', dict(header, PG=[pg for pg in header['PG'] if pg.get('PN') != 'fibertools-rs']))
    gates = {'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}

    def msps(paths):
        payload = load_bam_payload([dict(dataset_id='x', paths=paths, chemistry='hia5-pacbio')],
                                   dict(chrom='chrT', start=0, end=8000), record_gate=record_gate(gates, paths))
        return sorted((u['read_name'], len(u['msp_intervals'])) for s in payload['strata'] for u in s['units'])
    alone = sorted(msps([fire]) + msps([plain]))
    assert msps([fire]) != msps([plain])                          # the file decides the gate's transform
    assert msps([fire, plain]) == alone and msps([plain, fire]) == alone


# ------------------------------------------------------------------ A-H9: haplotypes from admitted records only
def test_haplotypes_ignore_records_the_scan_left_out(tmp_path):
    from types import SimpleNamespace
    from fiberhmm.assoc.scanio import MoleculeIndex, haplotypes_from_bams
    me_bg = json.dumps({'schema': 5, 'signal_status': 'background'})
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0x800, '500M', 2000, {'HP': 2, 'bg': 1, 'me': me_bg,
                                                                 'MA': '500;nuc.:101-147'})])
    mi = MoleculeIndex()
    mi.add('mol', 'x', 'x')

    def hap(filters):
        policy = resolve_read_policy({'filters': filters} if filters else {})
        scan = SimpleNamespace(path=tmp_path, manifest=dict(read_policy=policy, outputs={},
                                                            datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
        return haplotypes_from_bams(scan, mi)[0]
    assert hap(None) == 0                                         # 3.3.1 (no filters): both records disagree
    assert hap({'signal': {'hideBackground': True}}) == 1         # 3.3.1: 0, the hidden record's HP=2 counted


# ------------------------------------------------------------------ A-M6: consensus evidence records its filters
def test_consensus_evidence_records_and_checks_its_read_filters(edge):
    from fiberhmm.inference.consensus.bam import check_saved_evidence, load_bam_payload
    from fiberhmm.inference.consensus.parameters import parse_options
    ds = [dict(dataset_id='x', paths=[edge['first']])]
    options = parse_options({'cr': {'engine': 'staged_native_families'}})
    plain = load_bam_payload(ds, REGION, options)
    assert all('read_filters' not in s['model_manifest'] for s in plain['strata'])   # unfiltered: 3.3.1's manifest
    check_saved_evidence(plain, options)
    gate = record_gate({'min_footprints': 5, 'qcfail': 'exclude'}, [edge['first']])
    gated = load_bam_payload(ds, REGION, options, record_gate=gate)
    assert all(s['model_manifest']['read_filters'] == {'min_footprints': 5, 'qcfail': 'exclude'}
               for s in gated['strata'])
    with pytest.raises(ValueError, match='read filters'):
        check_saved_evidence(gated, options)                      # the CLIs (no filters) refuse it
    with pytest.raises(ValueError, match='read filters'):
        check_saved_evidence(plain, options, gate)
    with pytest.raises(ValueError, match='read filters'):
        check_saved_evidence(gated, options, record_gate({'min_footprints': 6}, [edge['first']]))
    check_saved_evidence(gated, options, gate)


def test_state_at_reads_the_record_as_the_scan_did():
    from fiberhmm.scan.states import StateReader, state_at
    src = str(Path(__file__).parent / 'fixtures' / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.13_fire.bam')
    read = _records(src)['read_fwd']
    before = read.to_string()
    nucs = StateReader(read.header, nucleosomes='calls').nucleosomes(read)
    a, b = nucs[0]
    kw = dict(nucleosomes='calls', path=src)
    assert state_at(read, 'nfr.region', 'chrT', a + 10, a + 20, **kw) == '0'
    # a record the policy leaves out (no signal annotations: unknown, so requireDetectable drops it) is unmeasured
    assert state_at(read, 'nfr.region', 'chrT', a + 10, a + 20,
                    read_policy={'filters': {'signal': {'requireDetectable': True}}}, **kw) == '.'
    # quality gates read a copy: the caller's record is unchanged
    state_at(read, 'nfr.region', 'chrT', a + 10, a + 20, read_policy={'filters': NQ100}, **kw)
    assert read.to_string() == before
    with pytest.raises(ValueError, match='read_policy'):
        state_at(read, 'nfr.region', 'chrT', a + 10, a + 20, read_policy=[1], **kw)


# ------------------------------------------------------------------ Codex G1 follow-ups
def test_consensus_duplicates_leaves_peaks_own_duplicate_rule(edge):
    """consensus_duplicates acts in the consensus loaders only: peaks with include_duplicates keeps its duplicate."""
    from fiberhmm.scan.peaks_reads import compact_rows
    gate = record_gate({'consensus_duplicates': 'exclude'}, [edge['first']])
    with pysam.AlignmentFile(edge['first']) as bam:
        rows = {r['id'] for r in compact_rows(bam, 'chr1', 500, 5000, row_rule='records', include_duplicates=True,
                                              record_gate=gate)}
    assert 'm9/9001/ccs' in rows
    dup = next(r for r in _records(edge['first']).values() if r.query_name == 'm9/9001/ccs')
    assert gate.keeps(dup) and not gate.keeps_evidence(dup)


def test_a_qcfail_supplementary_is_no_anchor_under_the_qcfail_key(tmp_path):
    """view rule, no primary in view: two supplementary records of one molecule, the higher-MAPQ one plain QC-fail.
    The clean one is the row (before, the QC-fail one was picked as the anchor and then dropped: no row)."""
    from fiberhmm.scan.peaks_reads import compact_rows
    ma = '1000;nuc.:101-147,401-147'
    path = _bam(tmp_path / 'v.bam', [('m', 0x800 | 0x200, '1000M', 100, {'MA': ma, '_mapq': 60}),
                                     ('m', 0x800, '1000M', 150, {'MA': ma, '_mapq': 20})])
    gate = record_gate({'qcfail': 'exclude'}, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, 'chrT', 0, 20_000, row_rule='view', record_gate=gate)
    assert len(rows) == 1


def test_direct_calibrate_keeps_the_331_error_unless_asked(tmp_path, edge):
    """ScanInputs.empty_calibration: 'error' (default, what a 3.3.1 caller such as FiberBrowser 3.1.3's live nuc
    panel expects) raises; 'no_data' records the dataset as no data. fiberhmm-scan uses 'no_data'."""
    from fiberhmm.scan.modules.nuc import NucModule
    from fiberhmm.scan.types import Dataset, ScanInputs
    from fiberhmm.scan.reads import resolve_read_policy
    mod = NucModule()
    settings = mod.resolve({})
    policy = resolve_read_policy({'filters': {'min_footprints': 1000, 'qcfail': 'exclude'}})
    ds = Dataset('x', 0, 'ddda', (edge['first'],), ())

    class P:
        def report(self, *a, **k):
            pass
    with pytest.raises(ValueError, match='no records passing'):
        mod.calibrate(ScanInputs((ds,), policy, {'chr1': 6000}, ()), (), settings, tmp_path, P())
    cal = mod.calibrate(ScanInputs((ds,), policy, {'chr1': 6000}, (), empty_calibration='no_data'), (), settings,
                        tmp_path, P())
    assert 'x' in cal['no_data']


# ------------------------------------------------------------------ Codex G23 follow-ups
def test_gated_footprints_leave_holes_not_a_missing_row(tmp_path):
    """Two nq-20 nucleosomes with a linker between them, nq >= 100: the read track keeps the row (the linker is
    measured, the nucleosomes are holes), in peaks and in the survey."""
    from fiberhmm.scan.peaks_reads import compact_rows
    from fiberhmm.scan.reads import unit_survey
    from fiberhmm.scan.types import Dataset
    from fiberhmm.scan.units import plan
    tags = {'MA': '1000;nuc.Q:101-147,601-147', 'AQ': [20, 20]}
    path = _bam(tmp_path / 'g.bam', [('prim', 0, '1000M', 100, tags), ('supp', 0x800, '1000M', 100, tags)])
    gate = record_gate(NQ100, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = {r['id']: r['intervals'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records',
                                                              record_gate=gate)}
    assert set(rows) == {'prim', 'supp'}
    for ivs in rows.values():
        assert ivs == [[347, 700, -353]]                  # the linker (a gap tile); the nucleosomes are holes
    # a view inside a hole: no measurement there (3.3.2 before this fix: the supplementary's whole-view tile)
    with pysam.AlignmentFile(path) as bam:
        inside = compact_rows(bam, 'chrT', 210, 240, row_rule='records', record_gate=gate)
    assert inside == []
    unit = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)[0][0]
    ds = [Dataset('x', 0, 'hia5-pacbio', (path,), ())]
    callable_ = unit_survey(ds, unit, dict(resolve_read_policy({'filters': NQ100}), callable_min_molecules=1))
    assert callable_['callable']['x'] == [[100, 1100]]


def test_sampled_refinement_keeps_the_filter_receipt():
    from fiberhmm.inference.consensus.bam import check_saved_evidence
    from fiberhmm.inference.consensus.loader_sampling import SampledPayload
    from fiberhmm.inference.consensus.parameters import parse_options
    receipt = {'min_footprints': 5}
    body = {'strata': [{'dataset_id': 'x', 'units': [], 'model_manifest': {'read_filters': receipt}}]}
    payload = SampledPayload(body, lambda req: {'strata': [{'dataset_id': 'x', 'units': [1], 'model_manifest': {}}]})
    payload.refine({})
    assert payload['strata'][0]['model_manifest']['read_filters'] == receipt
    with pytest.raises(ValueError, match='read filters'):
        check_saved_evidence(payload, parse_options({}))


def test_a_receipt_is_a_copy():
    gate = record_gate(NQ100, [])
    gate.receipt()['quality'][0]['min_value'] = 250
    assert gate.nq_gate() == 100 and record_gate(NQ100, []).receipt() == {'quality': NQ100['quality']}


def test_consensus_duplicates_alone_reads_records_as_they_are(tmp_path):
    """consensus_duplicates acts in the consensus loaders only: the read-track normalisation stays off."""
    path = _bam(tmp_path / 'n.bam', [('r', 0, '1000M', 100, {'MA': 'invalid', 'Ma': '1000;nuc+:101-147'})])
    for gate in (record_gate({'consensus_duplicates': 'exclude'}, [path]),):
        assert not gate.active
        read = _records(path)['r']
        gate.normalize(read)
        assert read.get_tag('MA') == 'invalid'
    assert record_gate({'qcfail': 'exclude'}, [path]).active


def test_default_peaks_never_decodes_a_dropped_duplicates_chimera_tag(tmp_path):
    """3.3.1 left a duplicate out before reading its chimera tags; the qcfail key must not change that order."""
    from fiberhmm.inference import chimeras
    from fiberhmm.scan.peaks_reads import _anchors
    path = _bam(tmp_path / 'd.bam', [('d', 0x400 | 0x200, '1000M', 100, {'MA': '1000;nuc.:101-147'})])
    calls = []
    real = chimeras.is_marked_chimera
    try:
        chimeras.is_marked_chimera = lambda r: calls.append(r.query_name) or real(r)
        with pysam.AlignmentFile(path) as bam:
            list(_anchors(bam, 'chrT', 0, 20_000, row_rule='records'))
    finally:
        chimeras.is_marked_chimera = real
    assert calls == []


def test_unparsable_ma_record_is_annotated_as_the_modules_read_it(tmp_path):
    """Codex E4: a filtered scan's modules read the Ma beside an unparsable MA; the annotated record carries that Ma
    (moved into the written MA) and the scan's marks, so fiberhmm-assoc can read it."""
    from fiberhmm.io.scan_ma import scan_groups_of
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'a.bam', [('r', 0, '1000M', 100, {'MA': 'invalid', 'Ma': '1000;nuc+:101-147'})])
    read = _records(path)['r']
    assert _annotate_read(read, [('nfr', '', 100, 200, None, [], '')], {'nfr': ''}, filtered=True) == 1
    ma = read.get_tag('MA')
    assert ma.startswith('1000;') and 'nuc+:101-147' in ma and not read.has_tag('Ma')
    assert scan_groups_of(read, {'nfr': {}})['nfr']
    # unfiltered: 3.3.1's record (the MA is left as it is)
    read = _records(path)['r']
    before = read.to_string()
    _annotate_read(read, None, {'nfr': ''}, filtered=False)
    assert read.to_string() == before


def test_quality_rewrites_keep_the_records_array_type(tmp_path):
    """Incompatible repeated sections with AQ values no byte holds: the rewrite keeps the record's array type."""
    path = _bam(tmp_path / 'o.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147;nuc.QQ:401-147'})])
    read = _records(path)['r']
    read.set_tag('AQ', array.array('H', [300, 20, 20]))
    record_gate({'qcfail': 'exclude'}, [path]).normalize(read)
    assert read.get_tag('MA') == '1000;nuc.Q:101-147'
    assert read.get_tag('AQ').typecode == 'H' and list(read.get_tag('AQ')) == [300]


def test_unreadable_signal_tag_is_unknown_not_an_error():
    from fiberhmm.scan.read_filters import keeps_signal

    class Read:
        def get_tag(self, name):
            if name == 'me':
                raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte')
            raise KeyError(name)
    assert keeps_signal(Read(), {'hideBackground': True}, {'tag_schema': 5})
    assert not keeps_signal(Read(), {'excludeUnscored': True}, {'tag_schema': 5})


def test_haplotypes_follow_the_chosen_admission_rule(tmp_path):
    """A-H9 (owner decision): a filtered scan's haplotypes come from the records the consensus loaders read, which
    admit duplicates; the read policy's own admission (duplicates out) is the opt-in alternative."""
    from types import SimpleNamespace
    from fiberhmm.assoc.scanio import MoleculeIndex, haplotypes_from_bams
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0x400, '1000M', 300, {'HP': 2, 'MA': '1000;nuc.:101-147'})])
    mi = MoleculeIndex()
    mi.add('mol', 'x', 'x')

    def hap(filters):
        policy = resolve_read_policy({'filters': filters} if filters else {})
        scan = SimpleNamespace(path=tmp_path, manifest=dict(read_policy=policy, outputs={},
                                                            datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
        return haplotypes_from_bams(scan, mi, admission=admission)[0]
    admission = 'consensus'
    assert hap(None) == 0                                         # unfiltered: 3.3.1 (every record counts)
    assert hap({'min_footprints': 1}) == 0                        # the loaders read the duplicate too
    assert hap({'min_footprints': 1, 'consensus_duplicates': 'exclude'}) == 1
    admission = 'read_policy'
    assert hap(None) == 0
    assert hap({'min_footprints': 1}) == 1                        # duplicates: exclude
    with pytest.raises(ValueError):
        admission = 'other'
        hap({'min_footprints': 1})


def test_haplotypes_come_from_the_records_the_consensus_loaders_read(tmp_path):
    """Codex E4: qcfail exclusion alone, a clean duplicate primary (HP 1) and a clean supplementary (HP 2): the
    loaders built the molecule from the primary, so HP is 1 (E4 gave 0 without the supplementary, 2 with it)."""
    from types import SimpleNamespace
    from fiberhmm.assoc.scanio import MoleculeIndex, haplotypes_from_bams
    path = _bam(tmp_path / 'h.bam', [('x', 0x400, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0x800, '1000M', 3000, {'HP': 2, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0, '1000M', 5000, {'HP': 3, 'MA': '1000;nuc.:101-147', '_mapq': 5})])
    mi = MoleculeIndex()
    mi.add('mol', 'x', 'x')
    loader = {'loader': 'fiberhmm.inference.consensus.bam.load_bam_payload'}
    settings = {'resolved': {'input': {'minimum_mapq': 10}}}
    scan = SimpleNamespace(path=tmp_path, manifest=dict(
        read_policy=resolve_read_policy({'filters': {'qcfail': 'exclude'}}), outputs={},
        modules={'fp': {'settings': settings, 'load_policy': loader}},
        datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
    assert haplotypes_from_bams(scan, mi)[0] == 1                 # supplementary and MAPQ 5 < 10 left out


def test_population_keeps_distinct_records_of_one_key(tmp_path):
    from fiberhmm.nuc.thinning import _record_iter
    path = _bam(tmp_path / 't.bam', [('t', 0, '1000M', 100, {'MA': '1000;nuc.:101-147'}),
                                     ('t', 0, '1000M', 100, {'MA': '1000;nuc.:401-147'})])
    regions = [('chrT', 0, 600), ('chrT', 500, 2000)]               # overlapping: every record fetched twice
    with pysam.AlignmentFile(path) as bam:
        assert len(list(_record_iter(bam, regions))) == 1         # 3.3.1's key (unfiltered: unchanged)
    with pysam.AlignmentFile(path) as bam:
        assert len(list(_record_iter(bam, regions, keep=lambda r: True))) == 2


def test_min_mapq_alone_keeps_the_331_error(tmp_path, edge):
    """min_mapq is an admission key FiberHMM had before 3.3.1: alone it reads records as 3.3.1 did, so a dataset it
    empties stops the scan as in 3.3.1 (no-data calibration belongs to the 3.3.1-or-later filters)."""
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    with pytest.raises(ValueError, match='no records passing'):
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, modules=['peaks', 'nuc'],
                  out=tmp_path / 'scan', annotate=False, read_policy={'filters': {'min_mapq': 70}}, cores=1)


def test_a_new_filter_beside_min_mapq_gives_no_data(tmp_path, edge):
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    out = tmp_path / 'scan'
    run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, modules=['peaks', 'nuc'], out=out,
              annotate=False, read_policy={'filters': {'min_mapq': 70, 'min_footprints': 1}}, cores=1)
    assert 'x' in json.loads((out / 'nuc' / 'extra' / 'calibration.json').read_text())['no_data']


def test_a_subclass_with_its_own_run_unit_keeps_the_error(tmp_path, edge):
    """FiberBrowser's live nuc module overrides run_unit and reads every dataset's calibration: no_data is not
    offered to it."""
    from fiberhmm.scan.modules.nuc import NucModule
    from fiberhmm.scan.types import Dataset, ScanInputs

    class Live(NucModule):
        def run_unit(self, *a, **k):
            raise AssertionError
    mod = Live()
    policy = resolve_read_policy({'filters': {'min_footprints': 1000, 'qcfail': 'exclude'}})
    inputs = ScanInputs((Dataset('x', 0, 'ddda', (edge['first'],), ()),), policy, {'chr1': 6000}, (),
                        empty_calibration='no_data')

    class P:
        def report(self, *a, **k):
            pass
    with pytest.raises(ValueError, match='no records passing'):
        mod.calibrate(inputs, (), mod.resolve({}), tmp_path, P())


def test_continuing_a_scan_made_under_earlier_filter_rules_is_refused(tmp_path, edge):
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.runner import ScanRefused
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    out = tmp_path / 'scan'
    kw = dict(modules=['peaks'], out=out, annotate=False, read_policy={'filters': NQ100}, cores=1)
    run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, **kw)
    key = json.loads((out / 'work' / 'scan_key.json').read_text())
    assert key['read_rules'] == '3.3.2'
    key.pop('read_rules')
    key['base'] = 'an earlier base'                                   # as FiberHMM 3.3.1 wrote it
    (out / 'work' / 'scan_key.json').write_text(json.dumps(key))
    with pytest.raises(ScanRefused, match='earlier FiberHMM'):
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], units, continue_run=True, **kw)


# ------------------------------------------------------------------ Codex E1 follow-ups
def test_filters_active_and_read_rules():
    from fiberhmm.scan.reads import filters_active
    from fiberhmm.scan.runner import read_rules
    assert not filters_active(resolve_read_policy({})['filters'])
    assert not filters_active(resolve_read_policy({'filters': {'consensus_duplicates': 'exclude'}})['filters'])
    assert read_rules(resolve_read_policy({})) is None
    # the admission keys FiberHMM had before 3.3.1, alone or together: 3.3.1's reading and scan ID
    legacy = dict(min_mapq=30, duplicates='include', secondary='include', supplementary='exclude', chimeras='include')
    for key, value in [*legacy.items(), ('all', None)]:
        policy = resolve_read_policy({'filters': legacy if key == 'all' else {key: value}})
        assert not filters_active(policy['filters']) and read_rules(policy) is None, key
    # a 3.3.1-or-later key: 3.3.2's rules (the consensus-only keys change the ID without reading records otherwise)
    for new in ({'min_footprints': 1}, {'qcfail': 'exclude'}, {'min_fp_quality': 10}, dict(legacy, min_footprints=1)):
        policy = resolve_read_policy({'filters': new})
        assert filters_active(policy['filters']) and read_rules(policy) == '3.3.2', new
    policy = resolve_read_policy({'filters': {'consensus_nonspanning': 'exclude'}})
    assert not filters_active(policy['filters']) and read_rules(policy) == '3.3.2'


def test_unfiltered_annotation_is_331s(tmp_path):
    """The unparsable-MA guard is for filtered scans only: an unfiltered scan annotates as 3.3.1 did."""
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'a.bam', [('r', 0, '400M50D600M', 100, {'MA': '1000;broken'})])
    read = _records(path)['r']
    assert _annotate_read(read, [('nfr', '', 510, 540, None, [], '')], {'nfr': ''}) == 0


def test_survey_follows_the_peaks_tiling(tmp_path):
    from fiberhmm.scan.reads import unit_survey
    from fiberhmm.scan.types import Dataset
    from fiberhmm.scan.units import plan
    from fiberhmm.scan.peaks_reads import compact_rows
    unit = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)[0][0]

    def both(name, cigar, tags):
        path = _bam(tmp_path / f'{name}.bam', [(name, 0, cigar, 100, tags)])
        gate = record_gate(NQ100, [path])
        with pysam.AlignmentFile(path) as bam:
            row = bool(compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate))
        ds = [Dataset('x', 0, 'hia5-pacbio', (path,), ())]
        cov = unit_survey(ds, unit, dict(resolve_read_policy({'filters': NQ100}), callable_min_molecules=1))
        return row, bool(cov['callable']['x'])
    # a TF call beside a gated nucleosome: the row keeps a gap, and the survey its coverage
    assert both('tf', '1000M', {'MA': '1000;nuc.Q:401-200;tf.Q:101-20', 'AQ': [20, 200]}) == (True, True)
    # adjacent gated nucleosomes across a deletion: no row, no coverage
    assert both('del', '500M100D500M', {'MA': '1000;nuc.Q:301-200,501-200', 'AQ': [20, 20]}) == (False, False)


def test_quality_emptied_record_is_no_consensus_evidence(tmp_path):
    path = _bam(tmp_path / 'e.bam', [('e', 0, '1000M', 100, {'MA': '1000;nuc.Q:1-1000', 'AQ': [20]}),
                                     ('s', 0x800, '1000M', 100, {'MA': '1000;nuc.Q:1-50', 'AQ': [20]})])
    gate = record_gate(NQ100, [path])
    recs = _records(path)
    assert not gate.keeps_evidence(recs['e'])
    from fiberhmm.scan.peaks_reads import compact_rows
    with pysam.AlignmentFile(path) as bam:
        assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate) == []


def test_state_at_admits_as_the_consensus_loaders(tmp_path):
    """A duplicate is consensus evidence unless consensus_duplicates: state_at measures it under qcfail exclude."""
    from fiberhmm.scan.states import StateReader, state_at
    src = str(Path(__file__).parent / 'fixtures' / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.13_fire.bam')
    read = _records(src)['read_fwd']
    read.is_duplicate = True
    a, _b = StateReader(read.header, nucleosomes='calls').nucleosomes(read)[0]
    kw = dict(nucleosomes='calls', path=src)
    assert state_at(read, 'nfr.region', 'chrT', a + 10, a + 20, read_policy={'qcfail': 'exclude'}, **kw) == '0'
    assert state_at(read, 'nfr.region', 'chrT', a + 10, a + 20, read_policy={'consensus_duplicates': 'exclude'},
                    **kw) == '.'


def test_receipts_are_per_stratum(edge):
    from fiberhmm.inference.consensus.bam import load_bam_payload
    paths = [edge['first']]
    payload = load_bam_payload([dict(dataset_id='a', paths=paths), dict(dataset_id='b', paths=paths)], REGION,
                               record_gate=record_gate({'min_footprints': 5}, paths))
    a, b = (s['model_manifest']['read_filters'] for s in payload['strata'])
    a.clear()
    assert b == {'min_footprints': 5}


def test_module_receipt_unchanged_without_a_quality_floor():
    from fiberhmm.scan.runner import _module_block
    from fiberhmm.scan.modules.peaks import PeaksModule

    class Custom(PeaksModule):
        def load_policy(self, settings):
            return dict(super().load_policy(settings), min_fp_quality=None)
    mod = Custom()
    block = _module_block('peaks', mod, mod.resolve({}), None, resolve_read_policy({}))
    assert block['load_policy']['min_fp_quality'] is None


def test_sampled_replay_remembers_a_recall_exclusion(tmp_path, monkeypatch):
    """Four Hia5 molecules, one with an inconsistent annotation (hard clip, MA one base longer), sampled one at a
    time: the later tranche meets the excluded molecule again after its alignment was dropped. 3.3.1 stopped
    ('could not identify every representative alignment'); now it is excluded again, as a full load excludes it."""
    import fiberhmm.inference.consensus.loader_sampling as LS
    from fiberhmm.inference.consensus.bam import load_bam_payload
    from fiberhmm.inference.consensus.parameters import parse_options
    src = Path(__file__).parent / 'fixtures' / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.6.2_fire.bam'
    with pysam.AlignmentFile(str(src)) as b:
        header = b.header
        rev = next(r for r in b.fetch(until_eof=True) if r.is_reverse)
    path = tmp_path / 'e.bam'
    with pysam.AlignmentFile(str(path), 'wb', header=header) as out:
        for i in range(4):
            a = pysam.AlignedSegment.fromstring(rev.to_string(), out.header)
            a.query_name = f'r{i}'
            if i == 1:
                a.cigarstring = f'{rev.query_length}M1H'
                n, rest = str(a.get_tag('MA')).split(';', 1)
                a.set_tag('MA', f'{int(n) + 1};{rest}')
            out.write(a)
    pysam.index(str(path))
    monkeypatch.setattr(LS, 'OVERSAMPLE', 1.0)
    opts = parse_options({'cr': {'engine': 'lattice_recaller'},
                          'recaller': {'max_discovery_molecules': 1, 'max_quantification_molecules': 1, 'sample_seed': 1}})
    payload = load_bam_payload([dict(dataset_id='x', paths=[str(path)], chemistry='hia5-pacbio')],
                               dict(chrom='chrT', start=0, end=8000), opts)
    assert 'r1' not in {u['read_name'] for s in payload['strata'] for u in s['units']}


# ------------------------------------------------------------------ Codex E2 follow-ups
def test_any_gate_replays_each_file_on_its_own(tmp_path):
    """One reverse Hia5 record in a molecular-frame file and an SEQ-frame file: two molecules under any gate
    (consensus_duplicates alone included); unfiltered loads keep 3.3.1's single replay (one unit)."""
    import re
    from fiberhmm.inference.consensus.bam import load_bam_payload
    src = Path(__file__).parent / 'fixtures' / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.6.2_fire.bam'
    with pysam.AlignmentFile(str(src)) as b:
        header = b.header.to_dict()
        rev = next(r for r in b.fetch(until_eof=True) if r.is_reverse)

    def write(path, hdr):
        with pysam.AlignmentFile(str(path), 'wb', header=hdr) as out:
            out.write(pysam.AlignedSegment.fromstring(rev.to_string(), out.header))
        pysam.index(str(path))
        return str(path)
    seq_pg = [{k: (re.sub('coord=molecular', '', v) if k in ('CL', 'DS') else v) for k, v in pg.items()}
              for pg in header['PG']]
    mol = write(tmp_path / 'mol.bam', header)
    seq = write(tmp_path / 'seq.bam', dict(header, PG=seq_pg, CO=[c for c in header.get('CO', [])
                                                                   if 'molecular' not in c]))

    def units(paths, gate):
        payload = load_bam_payload([dict(dataset_id='x', paths=paths, chemistry='hia5-pacbio')],
                                   dict(chrom='chrT', start=0, end=8000), record_gate=gate)
        return sum(len(s['units']) for s in payload['strata'])
    assert units([mol, seq], None) == units([seq, mol], None) == 1
    gate = record_gate({'consensus_duplicates': 'exclude'}, [mol, seq])
    assert units([mol, seq], gate) == units([seq, mol], gate) == 2


def test_emptied_records_are_left_out_by_every_reader(tmp_path):
    """The gate reads the record as the read track does before deciding: an unusable MA beside an Ma whose only
    nucleosome the nq gate removes, and legacy calls the footprint floor and the nq gate together remove."""
    path = _bam(tmp_path / 'm.bam', [
        ('ma', 0, '1000M', 100, {'MA': 'invalid', 'Ma': '1000;nuc.Q:401-200', 'Aq': [20]}),
        ('leg', 0, '1000M', 100, {'ns': [100, 400], 'nl': [200, 200], 'nq': [20, 80]})])
    recs = _records(path)
    assert not record_gate(NQ100, [path]).keeps(recs['ma'])
    assert not record_gate(dict(NQ100, min_fp_quality=50), [path]).keeps(recs['leg'])
    assert record_gate(dict(NQ100, min_fp_quality=10), [path]).keeps(recs['ma']) is False
    assert record_gate({'min_fp_quality': 10}, [path]).keeps(recs['leg'])


def test_normalisation_never_turns_a_called_record_accessible(tmp_path):
    """Codex E4/E5: an MA whose only calls sit in an incompatible repeated section has no usable call for the read
    track. Under filters the record is left out: dropping the section let the gate count stale ns/nl calls (and
    peaks draw a whole-read tile); keeping it let the nfr/nuc decoders read calls the read track never shows."""
    from fiberhmm.scan.peaks_reads import compact_rows
    tags = {'MA': '1000;nuc.Q:;nuc.QQ:401-200', 'AQ': [190, 200]}
    path = _bam(tmp_path / 'n.bam', [('r', 0, '1000M', 100, tags),
                                     ('s', 0, '1000M', 100, dict(tags, ns=[100, 500], nl=[147, 147]))])
    recs = _records(path)
    for name in 'rs':
        for filters in ({'uncalled': 'exclude'}, {'min_footprints': 1}, {'min_footprints': 2}):
            assert not record_gate(filters, [path]).keeps(recs[name]), (name, filters)
    with pysam.AlignmentFile(path) as bam:
        assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records',
                            record_gate=record_gate({'min_footprints': 2}, [path])) == []


def test_peaks_reads_legacy_calls_beside_an_ma_without_calls_under_a_gate(tmp_path):
    """FiberBrowser reads an MA only when it holds a non-empty call group: beside an MA whose groups are all empty
    the row comes from ns/nl (as the gate's count does). Unfiltered peaks keep 3.3.1's neutral row."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'e.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:', 'ns': [100, 500], 'nl': [147, 147]})])
    with pysam.AlignmentFile(path) as bam:
        plain = [r['intervals'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records')]
    with pysam.AlignmentFile(path) as bam:
        gated = [r['intervals'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records',
                                                      record_gate=record_gate({'min_footprints': 2}, [path]))]
    assert plain == [[[100, 1100, 0]]]
    assert gated and all(size != 0 for _a, _b, size in gated[0]) and any(size > 0 for _a, _b, size in gated[0])


def test_haplotypes_ignore_an_emptied_supplementary(tmp_path):
    from types import SimpleNamespace
    from fiberhmm.assoc.scanio import MoleculeIndex, haplotypes_from_bams
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.Q:101-147', 'AQ': [200]}),
                                     ('x', 0x800, '1000M', 3000, {'HP': 2, 'MA': '1000;nuc.Q:1-1000', 'AQ': [20]})])
    mi = MoleculeIndex()
    mi.add('mol', 'x', 'x')
    scan = SimpleNamespace(path=tmp_path, manifest=dict(read_policy=resolve_read_policy({'filters': NQ100}),
                                                        outputs={},
                                                        datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
    assert haplotypes_from_bams(scan, mi)[0] == 1


def test_a_nucleosome_only_record_needs_no_fire_verdict(tmp_path, monkeypatch):
    from fiberhmm.scan.read_filters import RecordGate
    path = _bam(tmp_path / 'f.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147', 'AQ': [200]})])
    gate = record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [path])

    def ambiguous(*a, **k):
        raise ValueError('ambiguous FIRE verdict')
    monkeypatch.setattr(RecordGate, '_fire_file', ambiguous)
    read = _records(path)['r']
    gate.transform(read)                                  # no MSP to gate: no verdict asked
    assert read.get_tag('MA') == '1000;nuc.Q:101-147'


def test_filtered_scans_name_their_rules_in_the_scan_id():
    from fiberhmm.scan.runner import scan_id_of
    manifest = dict(schema=1, reference=dict(contigs_sha256='c'), datasets=[], read_policy={'filters': NQ100},
                    units={}, modules={})
    plain = scan_id_of(manifest)
    assert scan_id_of(dict(manifest, read_rules='3.3.2')) != plain


def test_annotation_keeps_wide_quality_arrays(tmp_path):
    from fiberhmm.io.scan_ma import replace_scan_groups
    path = _bam(tmp_path / 'w.bam', [('r', 0, '1000M', 100, {'MA': '1000;tf.Q:101-20'})])
    read = _records(path)['r']
    read.set_tag('AQ', array.array('H', [300]))
    replace_scan_groups(read, {'nfr': ('', [(400, 100, [], 'x')])})
    assert list(read.get_tag('AQ')) == [300]


def test_filtered_annotation_restores_a_record_it_cannot_annotate(tmp_path):
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'a.bam', [('r', 0, '1000M', 100, {'MA': 'invalid;nfr.:1-10', 'Ma': '1000;nuc+:101-147',
                                                             'An': 'a,b'})])
    read = _records(path)['r']
    before = read.to_string()
    assert _annotate_read(read, [('nfr', '', 100, 200, None, [], '')], {'nfr': ''}, filtered=True) == -1
    assert read.to_string() == before


# ------------------------------------------------------------------ Codex E3 follow-ups
def test_lowercase_ma_is_read_normalised_by_the_call_rule(tmp_path):
    path = _bam(tmp_path / 'l.bam', [('r', 0, '1000M', 100, {'Ma': '1000;nuc.Q:;nuc.QQ:401-200', 'Aq': [190, 200]}),
                                     ('s', 0, '1000M', 100, {'Ma': '1000;nuc.Q:301-147;nuc.QQ:401-200',
                                                             'Aq': [190, 190, 200]})])
    recs = _records(path)
    assert not record_gate({'min_footprints': 1}, [path]).keeps(recs['r'])
    gate = record_gate({'min_footprints': 1}, [path])
    assert gate.keeps(recs['s']) and gate._normalized_view(recs['s']).get_tag('Ma') == '1000;nuc.Q:301-147'


def test_peaks_terminal_gaps_setting_decides_its_rows(tmp_path):
    """With terminal gaps shown, a gated nucleosome leaves the two terminal gaps: peaks keeps the row (the gate's
    whole-row check uses the read track's default and is not applied to peaks' own tiling)."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 't.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200', 'AQ': [20]})])
    gate = record_gate(NQ100, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate, hide_terminal_gaps=False)
    assert [r['intervals'] for r in rows] == [[[100, 500, -400], [700, 1100, -400]]]


def test_fire_verdict_follows_msp_and_fire_calls(tmp_path, monkeypatch):
    from fiberhmm.scan import read_filters as RF
    recs = _records(_bam(tmp_path / 'c.bam', [
        ('fire', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200;fire.Q:101-100', 'AQ': [200, 5]}),
        ('empty', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200;msp.Q:', 'AQ': [200]})]))
    assert RF._has_msp_calls(recs['fire']) and not RF._has_msp_calls(recs['empty'])


def test_population_loaders_name_each_records_file(tmp_path, edge):
    from fiberhmm.nuc.thinning import load_population
    seen = set()

    def read_filter(r):
        seen.add(read_filter.current_path)
        return True
    load_population([edge['first']], n_population=2, regions=[('chr1', 0, 6000)], read_filter=read_filter,
                    fiber_reads=False, filter_before_dedup=True)
    assert seen == {edge['first']}


def test_annotation_keeps_unsigned_wide_quality(tmp_path):
    from fiberhmm.io.scan_ma import replace_scan_groups
    read = _records(_bam(tmp_path / 'u.bam', [('r', 0, '1000M', 100, {'MA': '1000;tf.Q:101-20'})]))['r']
    read.set_tag('AQ', array.array('I', [2147483648]))
    replace_scan_groups(read, {'nfr': ('', [(400, 100, [], 'x')])})
    assert list(read.get_tag('AQ')) == [2147483648]


def test_truncated_nq_footprints_leave_holes_under_the_gate(tmp_path):
    """FiberBrowser applies the nq gate once a read has qualities: a footprint past them is dropped too."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'q.bam', [('r', 0, '1000M', 100, {'ns': [100, 400], 'nl': [200, 200], 'nq': [200]})])
    gate = record_gate(NQ100, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate)
    assert [r['intervals'] for r in rows] == [[[200, 400, 200], [400, 500, -100]]]


def test_haplotypes_skip_duplicates_the_consensus_loaders_left_out(tmp_path):
    from types import SimpleNamespace
    from fiberhmm.assoc.scanio import MoleculeIndex, haplotypes_from_bams
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0x400, '1000M', 300, {'HP': 2, 'MA': '1000;nuc.:101-147'})])
    mi = MoleculeIndex()
    mi.add('mol', 'x', 'x')
    policy = resolve_read_policy({'filters': {'consensus_duplicates': 'exclude'}})
    scan = SimpleNamespace(path=tmp_path, manifest=dict(read_policy=policy, outputs={},
                                                        datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
    assert haplotypes_from_bams(scan, mi)[0] == 1


def test_record_probe_accepts_any_file_name(edge):
    """Codex E4: the probe names each record's file; a valid POSIX name that is not UTF-8 (Linux allows it) must not
    stop a default calibration (os.fsdecode, never .decode())."""
    import os
    from fiberhmm.scan.modules.nuc import _RecordProbe
    seen = []

    def keep(r):
        seen.append(keep.current_path)
        return True

    class OddName:
        def __init__(self, bam):
            self.bam, self.filename, self.references = bam, b'/data/odd\xff.bam', bam.references

        def fetch(self, *a):
            return self.bam.fetch(*a)

        def close(self):
            self.bam.close()
    with _RecordProbe((edge['first'],), keep) as probe:
        probe.bams = [OddName(b) for b in probe.bams]
        assert probe('chr1', 0, 6000)
    assert seen[0] == os.fsdecode(b'/data/odd\xff.bam')


# ------------------------------------------------------------------ Codex E4 follow-ups (second cycle)
def test_a_footprint_floor_never_lifts_the_nq_gate(tmp_path):
    """Codex E4: ns [100, 500], nq [20] (truncated), min_fp_quality 50 and nq >= 100. The floor removes the only
    scored call; the read still has qualities, so the gate drops the unscored call too (as the transformed record
    does): no row."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'q.bam', [('r', 0, '1000M', 100, {'ns': [100, 500], 'nl': [147, 147], 'nq': [20]})])
    gate = record_gate(dict(NQ100, min_fp_quality=50), [path])
    with pysam.AlignmentFile(path) as bam:          # peaks reads with the policy's floor (scan/modules/peaks.py)
        assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate, min_fp_quality=50) == []
    read = _records(path)['r']
    gate.transform(read)
    assert not read.has_tag('ns') or list(read.get_tag('ns')) == []


def test_a_lone_gated_call_gives_no_callable_coverage(tmp_path):
    """Codex E4 (A-H6): a lone 101-147 call scored 20 on a 1000M record under nq >= 100. The terminal-gap rule takes
    its row with or without the gate; the gate removes its every call, so it measures nothing."""
    from fiberhmm.scan.reads import unit_survey
    from fiberhmm.scan.types import Dataset
    from fiberhmm.scan.units import plan
    path = _bam(tmp_path / 'l.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147', 'AQ': [20]}),
                                     ('k', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147', 'AQ': [200]})])
    recs = _records(path)
    gate = record_gate(NQ100, [path])
    assert gate.quality_emptied(recs['r']) and not gate.keeps(recs['r'])
    assert not gate.quality_emptied(recs['k'])
    unit = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)[0][0]
    one = _bam(tmp_path / 'one.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147', 'AQ': [20]})])
    ds = [Dataset('x', 0, 'hia5-pacbio', (one,), ())]

    def runs(policy):
        return unit_survey(ds, unit, dict(resolve_read_policy(policy), callable_min_molecules=1))['callable']['x']
    assert runs({}) == [[100, 1100]]                                # 3.3.1
    assert runs({'filters': NQ100}) == []


def test_signal_filters_that_empty_a_dataset_give_no_nuc_data(tmp_path, edge):
    """Codex E4 (A-M4): a signal-BAM input whose signal filters leave no record: nuc records no data and peaks
    runs, without any read-policy filter. A signal-BAM input without signal filters keeps 3.3.1's error."""
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.signal import PREFIX
    path = tmp_path / 'signal.bam'
    with pysam.AlignmentFile(edge['first']) as src:
        hdr = src.header.to_dict()
        hdr.setdefault('CO', []).append(PREFIX + json.dumps({'tag_schema': 5}))
        with pysam.AlignmentFile(str(path), 'wb', header=hdr) as dest:
            for read in src.fetch(until_eof=True):
                read.set_tag('bg', 1)
                dest.write(read)
    pysam.index(str(path))
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    spec = dict(dataset_id='x', paths=[str(path)], input_type='signal-bam', signal_filters={'hideBackground': True})
    out = tmp_path / 'scan'
    run_units([spec], units, modules=['peaks', 'nuc'], out=out, annotate=False, cores=1)
    cal = json.loads((out / 'nuc' / 'extra' / 'calibration.json').read_text())
    assert 'x' in cal['no_data']
    assert (out / 'peaks' / 'values.tsv.bgz').is_file()


def test_unfiltered_signal_input_keeps_the_331_error(tmp_path):
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.signal import PREFIX
    from test_scan_read_filters import HEADER
    hdr = json.loads(json.dumps(HEADER))
    hdr.setdefault('CO', []).append(PREFIX + json.dumps({'tag_schema': 5}))
    path = _bam(tmp_path / 'u.bam', [('u', 0, '1000M', 100, {})], header=hdr)
    units = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)
    with pytest.raises(Exception, match='no records passing'):
        run_units([dict(dataset_id='x', paths=[path], input_type='signal-bam')], units, modules=['nuc'],
                  out=tmp_path / 'scan', annotate=False, cores=1)


def test_consensus_nonspanning_keeps_records_covering_the_region(edge):
    """B-H8: Spanning reads only in the consensus loaders (opt-in): a record that does not cover the loaded region
    is no evidence; at the default every overlapping record is."""
    from fiberhmm.inference.consensus.bam import load_bam_payload
    ds = [dict(dataset_id='x', paths=[edge['first']])]
    region = dict(chrom='chr1', start=520, end=4520)

    def spans(gate=None):
        payload = load_bam_payload(ds, region, record_gate=gate)
        return [(u['reference_start'], u['reference_end']) for s in payload['strata'] for u in s['units']]
    every = spans()
    policy = resolve_read_policy({'filters': {'consensus_nonspanning': 'exclude'}})
    only = spans(record_gate(policy['filters'], [edge['first']]))
    assert every and only and len(only) < len(every)
    assert all(a <= 520 and b >= 4520 for a, b in only)
    assert any(not (a <= 520 and b >= 4520) for a, b in every)
    assert resolve_read_policy({'filters': {'consensus_nonspanning': 'include'}}) == resolve_read_policy({})
    from fiberhmm.scan.reads import filters_active
    assert not filters_active(policy['filters'])
    with pytest.raises(ValueError):
        resolve_read_policy({'filters': {'consensus_nonspanning': 'yes'}})


def test_a_spanning_gate_without_a_region_leaves_records_alone(edge):
    gate = record_gate({'consensus_nonspanning': 'exclude'}, [edge['first']])
    with pysam.AlignmentFile(edge['first']) as bam:
        reads = list(bam.fetch('chr1', 0, 6000))
    assert all(gate.keeps_evidence(r) for r in reads if not r.is_duplicate)
    assert gate.with_span(0, 10).span == (0, 10) and gate.span is None


# ------------------------------------------------------------------ Codex E5 follow-ups
def test_a_record_whose_only_calls_are_incompatible_repeats_is_left_out(tmp_path):
    """Codex E5: MA nuc.Q: empty, nuc.QQ: two calls. The read track ignores the repeat (no usable call); the nfr/nuc
    decoders would read it. Under any filter the record is left out; unfiltered scans read it as 3.3.1 did."""
    tags = {'MA': '1000;nuc.Q:;nuc.QQ:101-147,501-147', 'AQ': [20, 40, 20, 40]}
    path = _bam(tmp_path / 'i.bam', [('r', 0, '1000M', 100, tags)])
    read = _records(path)['r']
    for filters in (NQ100, {'qcfail': 'exclude'}, {'uncalled': 'exclude'}):
        assert not record_gate(filters, [path]).keeps(read), filters
    assert passes(read, resolve_read_policy({})['filters'])


def test_peaks_keeps_its_reading_of_an_ma_it_cannot_parse(tmp_path):
    """Codex E5: an MA FiberHMM cannot parse is not turned into one neutral tile under a gate."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'b.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200;bad', 'AQ': [20]})])

    def rows(gate):
        with pysam.AlignmentFile(path) as bam:
            return [r['intervals'] for r in compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate)]
    assert rows(record_gate(NQ100, [path])) == []
    assert rows(record_gate({'qcfail': 'exclude'}, [path])) == rows(None)


def test_quality_emptied_hard_clipped_supplementary_and_msp_records(tmp_path):
    """Codex E5 (A-H6): a hard-clipped supplementary whose one call the gate removes (peaks draws such a record as
    one neutral tile), and a primary whose one call the gate removes beside legacy MSPs: neither measures anything."""
    from fiberhmm.scan.peaks_reads import compact_rows
    from fiberhmm.scan.reads import unit_survey
    from fiberhmm.scan.types import Dataset
    from fiberhmm.scan.units import plan
    unit = plan({'chrT': 20_000}, genome=True, unit_bp=20_000, stride_bp=20_000)[0][0]
    cases = {'supp': (0x800, '100H1000M', {'MA': '1000;nuc.Q:401-200', 'AQ': [20]}),
             'msp': (0, '1000M', {'MA': '1000;nuc.Q:101-147', 'AQ': [20], 'as': [0, 247], 'al': [100, 753]})}
    for name, (flag, cigar, tags) in cases.items():
        path = _bam(tmp_path / f'{name}.bam', [(name, flag, cigar, 100, tags)])
        gate = record_gate(NQ100, [path])
        assert gate.quality_emptied(_records(path)[name]), name
        with pysam.AlignmentFile(path) as bam:
            assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate) == [], name
        ds = [Dataset('x', 0, 'hia5-pacbio', (path,), ())]
        cov = unit_survey(ds, unit, dict(resolve_read_policy({'filters': NQ100}), callable_min_molecules=1))
        assert cov['callable']['x'] == [], name


def test_haplotypes_follow_spanning_and_every_loader_floor(tmp_path, monkeypatch):
    """Codex E5 (A-H9): under consensus_nonspanning only records covering a unit give a haplotype; the loaders' MAPQ
    floor is the lowest of fp's and nfr's (nfr without an input block loads at 0)."""
    from types import SimpleNamespace
    from fiberhmm.assoc import scanio
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 0, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0, '500M', 200, {'HP': 2, 'MA': '500;nuc.:101-147', '_mapq': 20})])
    mi = scanio.MoleculeIndex()
    mi.add('mol', 'x', 'x')
    monkeypatch.setattr(scanio, '_unit_spans', lambda scan: {'chrT': [(100, 900)]})
    loader = {'loader': 'fiberhmm.inference.consensus.bam.load_bam_payload'}

    def hap(filters, modules):
        scan = SimpleNamespace(path=tmp_path, manifest=dict(
            read_policy=resolve_read_policy({'filters': filters}), outputs={}, modules=modules,
            datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
        return scanio.haplotypes_from_bams(scan, mi)[0]
    fp30 = {'fp': {'settings': {'resolved': {'input': {'minimum_mapq': 30}}}, 'load_policy': loader}}
    nfr0 = {'nfr': {'settings': {'loader': {}}, 'load_policy': loader}}
    assert hap({'qcfail': 'exclude'}, fp30) == 1                    # MAPQ 20 < 30
    assert hap({'qcfail': 'exclude'}, dict(fp30, **nfr0)) == 0       # nfr loads it at 0: both records count
    assert hap({'consensus_nonspanning': 'exclude'}, dict(fp30, **nfr0)) == 1   # [200, 700) covers no unit


def test_filtered_rewrites_keep_a_wide_unsigned_tag(tmp_path):
    """Codex E5: pysam reads XX:I:2147483648 back as a negative I and refuses to write it; a filtered rewrite of
    the record (normalize, annotation) keeps it byte for byte."""
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'w.bam', [('r', 0, '1000M', 100, {'MA': 'invalid', 'Ma': '1000;nuc+:101-147',
                                                             'XX': 2147483648})])
    read = _records(path)['r']
    assert 'XX:i:2147483648' in read.to_string()
    gate = record_gate({'qcfail': 'exclude'}, [path])
    gate.normalize(read)
    assert not read.has_tag('MA') and 'XX:i:2147483648' in read.to_string()
    read = _records(path)['r']
    assert _annotate_read(read, [('nfr', '', 100, 200, None, [], '')], {'nfr': ''}, filtered=True) == 1
    assert 'XX:i:2147483648' in read.to_string()


def test_filtered_record_reader_accepts_any_file_name():
    from fiberhmm.scan.reads import _bam_path
    import os

    class Odd:
        filename = b'/data/odd\xff.bam'
    assert _bam_path(Odd()) == os.fsdecode(b'/data/odd\xff.bam')


def test_spanning_applies_to_direct_loads_and_states(edge):
    """Codex E5 (B-H8): the sampling scan and state_at bind the region they read; state_at takes a whole read
    policy (caps alone included)."""
    from fiberhmm.inference.consensus.loader_sampling import scan
    from fiberhmm.scan.states import state_at
    gate = record_gate({'consensus_nonspanning': 'exclude'}, [edge['first']])
    region = dict(chrom='chr1', start=520, end=4520)
    _seen, every = scan([edge['first']], region, 0)
    _seen, only = scan([edge['first']], region, 0, gate)
    assert only and len(only) < len(every) and all(a <= 520 and b >= 4520 for _n, a, b in only)
    with pysam.AlignmentFile(edge['first']) as bam:
        short = next(r for r in bam.fetch('chr1', 0, 6000) if not r.is_secondary and not r.is_duplicate
                     and not (r.reference_start <= 520 and r.reference_end >= 4520))
    policy = {'filters': {'consensus_nonspanning': 'exclude'}}
    assert state_at(short, 'nfr.region', 'chr1', 520, 4520, read_policy=policy) == '.'
    state_at(short, 'nfr.region', 'chr1', 1000, 1100, read_policy={'caps': {'sample_seed': 1}})


def test_a_truncated_quality_array_counts_unscored_calls_per_call(tmp_path):
    """Codex E5: ns [100, 500], nq [20] under min_fp_quality 100: one call reaches the floor's count (the unscored
    one, as FiberBrowser's per-call rule), not both."""
    path = _bam(tmp_path / 't.bam', [('r', 0, '1000M', 100, {'ns': [100, 500], 'nl': [147, 147], 'nq': [20]})])
    read = _records(path)['r']
    assert not record_gate({'min_fp_quality': 100, 'min_footprints': 2}, [path]).keeps(read)
    assert record_gate({'min_fp_quality': 100, 'min_footprints': 1}, [path]).keeps(read)


def test_one_datasets_signal_filters_never_excuse_another_empty_dataset(tmp_path, edge):
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.signal import PREFIX
    sig = tmp_path / 'signal.bam'
    with pysam.AlignmentFile(edge['first']) as src:
        hdr = src.header.to_dict()
        hdr.setdefault('CO', []).append(PREFIX + json.dumps({'tag_schema': 5}))
        with pysam.AlignmentFile(str(sig), 'wb', header=hdr) as dest:
            for read in src.fetch(until_eof=True):
                read.set_tag('bg', 0)
                dest.write(read)
    pysam.index(str(sig))
    empty = tmp_path / 'empty.bam'
    with pysam.AlignmentFile(edge['first']) as src:
        with pysam.AlignmentFile(str(empty), 'wb', header=src.header) as dest:
            pass
    pysam.index(str(empty))
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    specs = [dict(dataset_id='s', paths=[str(sig)], input_type='signal-bam', signal_filters={'hideBackground': True}),
             dict(dataset_id='e', paths=[str(empty)])]
    with pytest.raises(Exception, match='no records passing the read policy for e'):
        run_units(specs, units, modules=['nuc'], out=tmp_path / 'scan', annotate=False, cores=1)


# ------------------------------------------------------------------ Codex E6 follow-ups
def test_emptiness_reads_legacy_nucleosomes_beside_ma_msps(tmp_path):
    """Codex E6 (A-H6): a hard-clipped supplementary whose MA holds only MSPs and whose one legacy nucleosome the
    gate removes measures nothing (no row, no callable coverage)."""
    from fiberhmm.scan.peaks_reads import compact_rows
    tags = {'MA': '1000;msp.:1-100,248-753', 'ns': [100], 'nl': [147], 'nq': [20]}
    path = _bam(tmp_path / 's.bam', [('s', 0x800, '100H1000M', 100, tags)])
    gate = record_gate(NQ100, [path])
    assert gate.quality_emptied(_records(path)['s'])
    with pysam.AlignmentFile(path) as bam:
        assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records', record_gate=gate) == []


def test_emptiness_needs_no_fire_verdict(tmp_path):
    """Codex E6: two files with one header but different FIRE verdicts, an nq gate and a FIRE gate. Emptiness reads
    only the nucleosome gates, so the ambiguity (which only MSP gating needs to resolve) cannot hide it."""
    from fiberhmm.scan.read_filters import RecordGate
    tags = {'MA': '1000;nuc.Q:101-147;msp.Q:248-753', 'AQ': [20, 246]}
    a = _bam(tmp_path / 'a.bam', [('s', 0x800, '100H1000M', 100, tags)])
    b = _bam(tmp_path / 'b.bam', [('s', 0x800, '100H1000M', 100, tags)])
    gate = RecordGate(dict(quality=[{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100},
                                    {'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]), [a, b])
    gate._fire_file = lambda header, path=None: (_ for _ in ()).throw(ValueError('ambiguous'))
    assert gate.quality_emptied(_records(a)['s'])


def test_peaks_skips_a_record_left_uncalled_by_normalizing(tmp_path):
    """Codex E6: an unparsable MA beside an Ma with no calls is an uncalled record for the read track: no row (3.3.1
    gave none either)."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'u.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:401-200;bad', 'AQ': [20],
                                                             'Ma': '1000;nuc.Q:'})])
    for filters in (NQ100, {'qcfail': 'exclude'}):
        with pysam.AlignmentFile(path) as bam:
            assert compact_rows(bam, 'chrT', 0, 20_000, row_rule='records',
                                record_gate=record_gate(filters, [path])) == [], filters


def test_an_ignored_lowercase_tag_never_vetoes_the_uppercase_calls(tmp_path):
    path = _bam(tmp_path / 'v.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,501-147', 'AQ': [200, 200],
                                                             'Ma': '1000;nuc.Q:;nuc.QQ:301-147', 'Aq': [20, 20]})])
    assert record_gate({'qcfail': 'exclude'}, [path]).keeps(_records(path)['r'])


def test_haplotypes_ignore_records_outside_the_scans_units(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fiberhmm.assoc import scanio
    path = _bam(tmp_path / 'h.bam', [('x', 0, '1000M', 100, {'HP': 1, 'MA': '1000;nuc.:101-147'}),
                                     ('x', 0, '1000M', 5000, {'HP': 2, 'MA': '1000;nuc.:101-147'})])
    mi = scanio.MoleculeIndex()
    mi.add('mol', 'x', 'x')
    monkeypatch.setattr(scanio, '_unit_spans', lambda scan: {'chrT': [(200, 700)]})
    scan = SimpleNamespace(path=tmp_path, manifest=dict(
        read_policy=resolve_read_policy({'filters': {'qcfail': 'exclude'}}), outputs={},
        datasets=[dict(dataset_id='x', files=[dict(path=path)])]))
    assert scanio.haplotypes_from_bams(scan, mi)[0] == 1
    assert scanio.haplotypes_from_bams(scan, mi, admission='read_policy')[0] == 0


def test_filtered_annotation_normalizes_incompatible_sections(tmp_path):
    """Codex E6: MA with a repeated nuc section of another spec (and too few AQ bytes for it): the modules read the
    first section; annotation writes the record normalized instead of aborting."""
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'a.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,501-147;nuc.QQ:301-147',
                                                             'AQ': [200, 200]})])
    read = _records(path)['r']
    assert _annotate_read(read, [('nfr', '', 100, 200, None, [], '')], {'nfr': ''}, filtered=True) == 1
    assert 'nuc.QQ' not in read.get_tag('MA') and 'nuc.Q:101-147,501-147' in read.get_tag('MA')


def test_filtered_annotation_keeps_records_normalizing_cannot_help(tmp_path):
    """Codex E6: both MA and Ma unusable, and a record whose only calls are incompatible repeats: their tags stay."""
    from fiberhmm.scan.finalize import _annotate_read
    path = _bam(tmp_path / 'k.bam', [('a', 0, '1000M', 100, {'MA': 'invalid', 'Ma': 'also bad'}),
                                     ('b', 0, '1000M', 100, {'MA': '1000;nuc.Q:;nuc.QQ:301-147', 'AQ': [20, 20]})])
    recs = _records(path)
    for name in 'ab':
        before = recs[name].to_string()
        _annotate_read(recs[name], None, {'nfr': ''}, filtered=True)
        assert recs[name].to_string() == before, name


def test_comma_string_qualities_are_not_read_digit_by_digit(tmp_path):
    path = _bam(tmp_path / 'z.bam', [('r', 0, '1000M', 100, {'ns': [100, 500], 'nl': [147, 147], 'nq': '200,200'})])
    assert record_gate({'min_fp_quality': 100}, [path]).keeps(_records(path)['r'])


def test_signal_intent_follows_the_input_not_a_shared_path(tmp_path):
    """Codex E6 (A-M4): two inputs whose materialized bytes coincide; only the one with signal filters is
    filtered."""
    from fiberhmm.scan.runner import resolve_datasets
    from test_scan_read_filters import HEADER
    path = _bam(tmp_path / 'p.bam', [('u', 0, '1000M', 100, {})], header=json.loads(json.dumps(HEADER)))
    ids = []
    resolve_datasets([dict(dataset_id='b', paths=[path]), dict(dataset_id='a', paths=[path])], ids)
    assert ids == ['b', 'a']


def test_an_ma_without_calls_is_read_as_it_is(tmp_path):
    """Codex E7 (reverting E6's rewrite): MA nuc.Q: (empty) beside two legacy calls. Normalizing leaves the record
    alone, as 3.3.1's decoders read it; the read track's legacy count and the gate's verdicts stand."""
    from fiberhmm.scan.read_filters import needs_normalizing
    path = _bam(tmp_path / 'e.bam', [('r', 0, '1000M', 100, {'MA': '1000;nuc.Q:;cpg+:', 'ns': [100, 500],
                                                             'nl': [147, 147]})])
    read = _records(path)['r']
    before = read.to_string()
    gate = record_gate({'min_footprints': 2}, [path])
    assert not needs_normalizing(read) and gate.keeps(read)
    gate.normalize(read)
    assert read.to_string() == before


def test_an_empty_ma_beside_legacy_calls_loads_as_in_331(tmp_path):
    """Codex E7 item 1: the Hia5 FIRE fixture's record with MA 8000;nuc.Q: and two legacy nucleosomes. 3.3.1 loads
    one molecule under min_footprints 2; 8468b4fa's empty-MA rewrite raised the legacy-frame error."""
    from golden331 import REAL
    from fiberhmm.inference.consensus.bam import load_bam_payload
    out = str(tmp_path / 'h.bam')
    with pysam.AlignmentFile(str(REAL['fh321_ft13'])) as b:
        header, r = b.header, next(b.fetch(until_eof=True))
    for tag in ('ns', 'nl', 'nq', 'as', 'al', 'Ma', 'Aq', 'MA', 'AQ', 'AN'):
        r.set_tag(tag, None)
    r.set_tag('MA', '8000;nuc.Q:')
    r.set_tag('ns', array.array('I', [296, 1201]))
    r.set_tag('nl', array.array('I', [150, 160]))
    with pysam.AlignmentFile(out, 'wb', header=header) as f:
        f.write(r)
    pysam.index(out)
    ds = [dict(dataset_id='x', paths=[out])]
    region = dict(chrom='chrT', start=0, end=8000)

    def units(payload):
        return sum(len(s.get('evidence_units', {}).get('units', s.get('units', [])) or []) for s in payload['strata'])
    assert units(load_bam_payload(ds, region)) == 1
    assert units(load_bam_payload(ds, region, record_gate=record_gate({'min_footprints': 2}, [out]))) == 1


def test_an_empty_ma_keeps_the_reverse_records_frame(tmp_path):
    """Codex E7 item 2: reverse 200S800M, stripped header, MA 1000;nuc.Q:;cpg+: and two legacy nucleosomes. The
    gate counts both (min_footprints 2 keeps the record), and an nq floor that keeps one call leaves it non-empty."""
    from test_scan_read_filters import HEADER
    stripped = {k: v for k, v in HEADER.items() if k in ('HD', 'SQ')}
    tags = {'MA': '1000;nuc.Q:;cpg+:', 'ns': [10, 400], 'nl': [147, 147]}
    path = _bam(tmp_path / 'r.bam', [('r', 16, '200S800M', 100, tags),
                                     ('q', 16, '200S800M', 100, dict(tags, nq=[200, 20]))], header=stripped)
    recs = _records(path)
    assert record_gate({'min_footprints': 2}, [path]).keeps(recs['r'])
    gate = record_gate({'min_fp_quality': 100}, [path])
    assert gate.keeps(recs['q']) and not gate.quality_emptied(recs['q'])


def test_annotation_rewrites_records_only_under_a_new_filter(tmp_path, edge):
    """Codex E7 item 4: min_mapq alone has no record gate, so the annotated BAM keeps 3.3.1's tags (a repeated nuc
    section stays); a 3.3.1-or-later filter normalizes the record as the modules read it."""
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.finalize import _normalizes
    with pysam.AlignmentFile(edge['first']) as bam:
        header = bam.header
        recs = list(bam.fetch(until_eof=True))
    plain = next(r for r in recs if not (r.is_duplicate or r.is_qcfail or r.is_supplementary or r.is_reverse))
    rep = pysam.AlignedSegment.fromstring(plain.to_string(), header)
    rep.query_name = 'm9/9201/ccs'
    n = rep.query_length
    rep.set_tag('MA', f'{n};nuc.Q:101-147,501-147;nuc.QQ:301-147')
    rep.set_tag('AQ', array.array('B', [200, 200, 200, 200]))
    path = str(tmp_path / 'rep.bam')
    with pysam.AlignmentFile(path, 'wb', header=header) as out:
        for r in sorted(recs + [rep], key=lambda r: (r.reference_start, r.query_name)):
            out.write(r)
    pysam.index(path)
    assert not _normalizes({'min_mapq': 1}, path) and _normalizes({'min_footprints': 1}, path)
    assert not _normalizes({'consensus_duplicates': 'exclude', 'duplicates': 'exclude'}, path)
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)

    def annotated(filters):
        out = tmp_path / ('scan_' + '_'.join(sorted(filters)))
        run_units([{'dataset_id': 'x', 'paths': [path]}], units, modules=['fp', 'nuc'], out=out, annotate=True,
                  read_policy={'filters': filters}, cores=1)
        bam_path = next((out / 'annotated').glob('*.bam'))
        with pysam.AlignmentFile(str(bam_path)) as bam:
            return next(str(r.get_tag('MA')) for r in bam.fetch(until_eof=True) if r.query_name == 'm9/9201/ccs')
    assert 'nuc.QQ:301-147' in annotated({'min_mapq': 1})
    assert 'nuc.QQ' not in annotated({'min_mapq': 1, 'min_footprints': 1})


GOLDEN_LEGACY_KEYS = Path(__file__).parent / 'data' / 'scan_legacy_keys_golden_331.json'


def test_pre_331_keys_equal_331(tmp_path):
    """The read-policy keys FiberHMM had before 3.3.1's filters (min_mapq, duplicates, secondary, supplementary,
    chimeras), alone and together, give what 3.3.1 gave: scan keys and read policy exactly (no read-rules
    revision), manifests, calibration records, tables and annotated BAMs (tests/golden331.capture_legacy_keys, the
    golden written with 3.3.1's code at 56eb567c). Only the 3.3.1-or-later filter keys change scan IDs."""
    from golden331 import capture_legacy_keys
    from test_scan_read_filters import _located, _same_value, _without_digests, _without_gap_seen
    import numpy
    golden = json.loads(GOLDEN_LEGACY_KEYS.read_text())
    got = {k: _without_gap_seen(v) for k, v in capture_legacy_keys(tmp_path / 'g').items()}
    exact = numpy.__version__ in golden['_env']['numpy'] and pysam.__version__ in golden['_env']['pysam']
    names = [k for k in golden if not k.startswith('_')]
    assert sorted(names) == sorted(got)
    for name in names:
        g, w = got[name], golden[name]
        assert 'read_rules' not in g['manifest'] and 'read_rules' not in g['scan_key'], name
        assert g['scan_key']['base'] == w['scan_key']['base'], name
        assert g['manifest']['read_policy'] == w['manifest']['read_policy'], name
        assert g['annotated'] == w['annotated'] if name != 'cli_all' else \
            _located(g['annotated']) == _located(w['annotated']), name
        g, w = _located(g), _located(w)
        if exact:
            assert g == w, name
            continue
        assert _same_value(g['tables'], w['tables'], name) is None
        assert _same_value(g['calibration'], w['calibration'], name) is None
        assert _same_value(_without_digests(g['manifest']), _without_digests(w['manifest']), name) is None


# ------------------------------------------------------------------ max_terminal_gap (FiberBrowser's Max gap)
def _gap_records(tmp_path):
    """Records whose terminal-gap verdict the browser decides in different ways (1000 bp alignments at 100)."""
    b_ma = '1000;nuc.Q:601-147'
    recs = [('near', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [200, 200]}),
            ('far', 0, '1000M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('far_tf', 0, '1000M', 100, {'MA': '1000;nuc.Q:601-147;tf+QQQ:51-20', 'AQ': [200, 200, 255, 255]}),
            ('far_supp', 0x800, '1000M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('far_hardclip', 0x800, '200H800M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('far_qcfail', 0x200, '1000M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('far_dup', 0x400, '1000M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('far_secondary', 0x100, '1000M', 100, {'MA': b_ma, 'AQ': [200]}),
            ('low_first', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,601-147', 'AQ': [20, 200]}),
            ('legacy_rev', 16, '1000M', 100, {'ns': [10], 'nl': [147]}),
            ('legacy_low_first', 0, '1000M', 100, {'ns': [100, 600], 'nl': [147, 147], 'nq': [20, 200]}),
            ('legacy_fwd', 0, '1000M', 100, {'ns': [10, 700], 'nl': [147, 147]}),
            ('msp_only', 0, '1000M', 100, {'MA': '1000;msp.:301-200'}),
            ('uncalled', 0, '1000M', 100, {}),
            # every footprint under a Min footprint quality of 100 (FiberBrowser f9bd7f4e7 / 99d9eb884)
            ('all_low', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [20, 30]}),
            ('all_low_supp', 0x800, '1000M', 100, {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [20, 30]}),
            ('legacy_all_low', 0, '1000M', 100, {'ns': [100, 800], 'nl': [147, 147], 'nq': [20, 30]})]
    return _bam(tmp_path / 'gap.bam', recs)


def _lift_gap_records(tmp_path):
    """An unrepaired graph lift (ft pg-lift): primaries whose Yf marks a source supplementary are hidden, not judged."""
    from test_scan_read_filters import HEADER
    header = json.loads(json.dumps(HEADER))
    header['PG'] = [{'ID': 'lift', 'PN': 'ft', 'CL': 'ft pg-lift x'}]
    far = '1000;nuc.Q:601-147'
    return _bam(tmp_path / 'lift.bam', [
        ('lift_far', 0, '1000M', 100, {'MA': far, 'AQ': [200], 'Yf': 2048}),
        ('lift_low', 0, '700S300M', 100, {'MA': '1000;nuc.Q:101-147', 'AQ': [20], 'Yf': 2048}),
        ('lift_kept_far', 0, '1000M', 100, {'MA': far, 'AQ': [200], 'Yf': 0}),
        ('lift_kept_low', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [20, 20], 'Yf': 0})], header)


def _gap_verdicts(path, threshold, floor=0):
    gate = record_gate({'max_terminal_gap': threshold, 'min_fp_quality': floor}, [path])
    return {n: gate.terminal_gap_rejects(gate._normalized_view(r)) for n, r in _records(path).items()}


def test_max_terminal_gap_is_opt_in_and_validated():
    from fiberhmm.scan.reads import filters_active
    from fiberhmm.scan.runner import read_rules
    assert resolve_read_policy({'filters': {'max_terminal_gap': None}}) == resolve_read_policy({})
    assert resolve_read_policy({'filters': {'max_terminal_gap': 0}}) == resolve_read_policy({})  # 0: off (Max gap 0)
    assert not filters_active({'max_terminal_gap': 0}) and read_rules({'filters': {'max_terminal_gap': 0}}) is None
    policy = resolve_read_policy({'filters': {'max_terminal_gap': 500}})
    assert policy['filters']['max_terminal_gap'] == 500
    assert filters_active(policy['filters']) and read_rules(policy) == '3.3.2'
    assert record_gate(policy['filters']).max_terminal_gap == 500
    for bad in (-1, True, '500', 1.5):
        with pytest.raises(ValueError):
            resolve_read_policy({'filters': {'max_terminal_gap': bad}})


def test_max_terminal_gap_verdicts(tmp_path):
    path = _gap_records(tmp_path)
    at500 = _gap_verdicts(path, 500)
    assert {n for n, v in at500.items() if v} == {'far', 'far_qcfail', 'far_dup', 'legacy_rev'}   # QC-fail judged
    # the TF call reaches the start; a supplementary at Min footprint quality 0 is an explicit-evidence row
    assert not at500['far_tf'] and not at500['far_supp'] and not at500['far_hardclip'] and not at500['uncalled']
    assert not at500['far_secondary']          # the browser's loader reads no secondary record (Codex E9)
    assert not _gap_verdicts(path, 5000)['far'] and _gap_verdicts(path, 50)['near']
    # Min footprint quality decides the first footprint (legacy nq); MA calls of any quality still mark the extent
    floor100 = _gap_verdicts(path, 500, floor=100)
    assert not at500['legacy_low_first'] and floor100['legacy_low_first'] and not floor100['low_first']
    # under a footprint floor a supplementary is judged; a hard-clipped one by its own calls (molecule-scoped MA)
    assert floor100['far_supp'] and _gap_verdicts(path, 50, floor=100)['far_hardclip'] and not floor100['far_hardclip']
    # a floor that fails every footprint: Max gap rejects the record, a supplementary too (no layer exemption)
    low = ('all_low', 'all_low_supp', 'legacy_all_low')
    assert all(floor100[n] for n in low) and not any(at500[n] for n in low)
    assert not any(_gap_verdicts(path, 0, floor=100)[n] for n in low)          # Max gap off: no verdict
    # an unrepaired lift's hidden ex-supplementaries are never judged (the browser's loader skips them; Codex E10)
    lift = _lift_gap_records(tmp_path)
    for floor in (0, 100):
        got = _gap_verdicts(lift, 500, floor=floor)
        assert not got['lift_far'] and not got['lift_low'] and got['lift_kept_far']
        assert got['lift_kept_low'] == (floor == 100)
    recs = _records(path)
    filters = resolve_read_policy({'filters': {'max_terminal_gap': 500}})['filters']
    # (far_dup and far_secondary leave by the duplicates and secondary keys, as without Max gap)
    assert {n for n, r in recs.items() if not passes(r, filters)} == {'far', 'far_qcfail', 'far_dup', 'far_secondary',
                                                                       'legacy_rev'}
    assert all(passes(r, resolve_read_policy({})['filters']) for n, r in recs.items()
               if not (r.is_duplicate or r.is_secondary))


def test_max_terminal_gap_reaches_the_consensus_loaders_and_scans(tmp_path, edge):
    from fiberhmm.inference.consensus.bam import load_bam_payload
    from fiberhmm.scan import plan, run_units

    def units(payload):
        return sum(len(s.get('evidence_units', {}).get('units', s.get('units', [])) or []) for s in payload['strata'])
    ds = [dict(dataset_id='x', paths=[edge['first']])]
    every = units(load_bam_payload(ds, REGION))
    tight = units(load_bam_payload(ds, REGION, record_gate=record_gate({'max_terminal_gap': 20}, [edge['first']])))
    assert every > 0 and tight < every
    plan_ = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    out = {}
    for name, filters in (('plain', {}), ('gap', {'max_terminal_gap': 20})):
        d = tmp_path / name
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], plan_, modules=['peaks', 'nuc'], out=d,
                  annotate=False, read_policy={'filters': filters}, cores=2)
        out[name] = json.loads((d / 'manifest.json').read_text())
    assert 'read_rules' not in out['plain'] and out['gap']['read_rules'] == '3.3.2'
    assert out['gap']['read_policy']['filters']['max_terminal_gap'] == 20
    assert 'max_terminal_gap' not in out['plain']['read_policy']['filters']
    assert out['gap']['scan_id'] != out['plain']['scan_id']


def _browser_rejects(key, gone) -> bool:
    """Whether FiberBrowser's verdict set holds the record. FiberBrowser 96ed227a8 keys a hard-clipped
    supplementary by the scoped record its loader judges (its CIGAR's H as S); earlier heads by the record's own."""
    if key in gone:
        return True
    return len(key) == 5 and isinstance(key[4], str) and 'H' in key[4] and key[:4] + (key[4].replace('H', 'S'),) in gone


def test_max_terminal_gap_matches_the_browser(tmp_path):
    """FiberBrowser's record-path decision (signal_bam_input.terminal_gap_rejected: its read loader's own) on the
    same records: synthetic edge cases, FiberBrowser's Max gap fixture, and the real-tool fixtures."""
    from test_scan_read_filters import _browser
    _browser()
    from services.compact_read_loader import gap_record_key
    from services.signal_bam_input import terminal_gap_rejected
    from golden331 import REAL
    fixtures = [(_gap_records(tmp_path), 'chrT', 0, 2000), (_lift_gap_records(tmp_path), 'chrT', 0, 2000),
                (str(Path(__file__).parent / 'fixtures' / 'fibertools_frame' / 'ft0.6.2_addnuc_fire.bam'), 'chrT', 0, 8000),
                (str(REAL['fh321_ft13']), 'chrT', 0, 8000), (str(REAL['fh300']), 'chrT', 0, 8000)]
    checked = 0
    for path, chrom, start, end in fixtures:
        with pysam.AlignmentFile(path) as bam:
            if chrom not in bam.references:
                chrom = bam.references[0]
            records = list(bam.fetch(chrom, start, end))
        for threshold in (50, 200, 500, 5000):
            for floor in (0, 100):
                gone = terminal_gap_rejected(path, chrom, start, end, threshold, min_fp_quality=floor)
                gate = record_gate({'max_terminal_gap': threshold, 'min_fp_quality': floor}, [path])
                for r in records:
                    mine = gate.terminal_gap_rejects(gate._normalized_view(r))
                    assert mine == _browser_rejects(gap_record_key(r), gone), (path, threshold, floor, r.query_name)
                    checked += 1
    assert checked > 100


def test_peaks_rows_follow_max_gap_not_the_drawn_threshold(tmp_path):
    """Codex E9: a record whose 585 bp leading gap passes Max gap 700 keeps its peaks row (FiberBrowser rejects by the
    request's Max gap alone); without the key, peaks' own 500 bp rule is 3.3.1's."""
    from fiberhmm.scan.peaks_reads import compact_rows
    path = _bam(tmp_path / 'p.bam', [('gap585', 0, '1000M', 100, {'MA': '1000;nuc.Q:586-147', 'AQ': [200]})])
    with pysam.AlignmentFile(path) as bam:
        plain = compact_rows(bam, 'chrT', 0, 2000)
        loose = compact_rows(bam, 'chrT', 0, 2000, record_gate=record_gate({'max_terminal_gap': 700}, [path]))
        tight = compact_rows(bam, 'chrT', 0, 2000, record_gate=record_gate({'max_terminal_gap': 300}, [path]))
    assert plain == [] and [r['id'] for r in loose] == ['gap585'] and tight == []


# ------------------------------------------------------------------ max_terminal_gap_seen (CLI scan reuse, Option A)
def _gap_fixture_paths(tmp_path):
    from golden331 import REAL
    return [_gap_records(tmp_path), _lift_gap_records(tmp_path),
            str(Path(__file__).parent / 'fixtures' / 'fibertools_frame' / 'ft0.6.2_addnuc_fire.bam'),
            str(REAL['fh321_ft13']), str(REAL['fh300'])]


def test_terminal_gap_measure_decides_the_verdict(tmp_path):
    """A record's measure decides the Max gap verdict at every threshold: ``g > T`` (inf: every T; None: none)."""
    import math
    from fiberhmm.scan.read_filters import RecordGate
    measured = 0
    for path in _gap_fixture_paths(tmp_path):
        with pysam.AlignmentFile(path) as bam:
            records = list(bam.fetch(until_eof=True))
        for floor in (0, 100):
            probe = RecordGate({'min_fp_quality': floor, 'max_terminal_gap': 1})
            for r in records:
                m = probe.terminal_gap_measure(probe._normalized_view(r))
                assert m is None or m == math.inf or isinstance(m, int)
                thresholds = {1, 50, 200, 350, 500, 5000}
                if isinstance(m, int):
                    thresholds |= {t for t in (m - 1, m, m + 1) if t > 0}
                    measured += 1
                for t in sorted(thresholds):
                    gate = record_gate({'max_terminal_gap': t, 'min_fp_quality': floor}, [path])
                    want = m is not None and (m == math.inf or m > t)
                    assert gate.terminal_gap_rejects(gate._normalized_view(r)) == want, (path, r.query_name, floor, t, m)
    assert measured > 30


def _scan_gap_seen(path, out, filters, unit_bp=2000, modules=('peaks',), paths=None):
    from fiberhmm.scan import plan, run_units
    with pysam.AlignmentFile(path) as bam:
        contigs = {bam.references[0]: bam.lengths[0]}
    planned = plan(contigs, genome=True, unit_bp=unit_bp, stride_bp=unit_bp)
    run_units([{'dataset_id': 'x', 'paths': list(paths or [path])}], planned, modules=list(modules), out=out,
              annotate=False, read_policy={'filters': filters}, cores=1)
    units = {u.unit_id: u for u in planned[0]}
    return json.loads((Path(out) / 'manifest.json').read_text()), units


def _reach(units, unit_id):
    """The spans a unit's value covers: its own and its planned neighbours' (seams, the peaks stitch)."""
    u = units[unit_id]
    return [(units[n].start, units[n].end) for n in (unit_id, u.left, u.right) if n in units]


def test_max_terminal_gap_seen_matches_the_browser(tmp_path):
    """Per unit, max_terminal_gap_seen is the smallest Max gap at which FiberBrowser's verdict
    (signal_bam_input.terminal_gap_rejected) hides none of the records it covers (the read policy's, duplicates
    included, over the unit and its planned neighbours): at it none, one bp under it some; null: some at every Max
    gap."""
    from test_scan_read_filters import _browser
    _browser()
    from services.compact_read_loader import gap_record_key
    from services.signal_bam_input import terminal_gap_rejected
    from fiberhmm.scan.reads import resolve_read_policy as resolve
    checked = 0
    for k, path in enumerate(_gap_fixture_paths(tmp_path)):
        for floor in (0, 100):
            filters = {'min_fp_quality': floor} if floor else {}
            manifest, units = _scan_gap_seen(path, tmp_path / f'scan{k}_{floor}', filters)
            seen = manifest['units']['max_terminal_gap_seen']
            assert manifest['units']['max_terminal_gap_seen_min_fp_quality'] == floor
            admit = dict(resolve({'filters': filters})['filters'], duplicates='include')
            with pysam.AlignmentFile(path) as bam:
                chrom = bam.references[0]
                for unit_id, value in seen.items():
                    recs = {}
                    for a, b in _reach(units, unit_id):
                        for r in bam.fetch(chrom, a, b):
                            if passes(r, admit):
                                recs[gap_record_key(r)] = r

                    def hidden(t):
                        return bool(recs) and bool(terminal_gap_rejected(path, chrom, 0, 0, t, records=list(recs.values()),
                                                                         min_fp_quality=floor))
                    if value is None:
                        assert hidden(10 ** 7), (path, unit_id)
                    else:
                        assert not hidden(max(1, value)), (path, unit_id, value)
                        if value >= 2:
                            assert hidden(value - 1), (path, unit_id, value)
                    checked += 1
    assert checked >= 10


def test_max_terminal_gap_seen_is_no_part_of_the_scan_id(tmp_path, edge):
    """The field is recorded beside the plan, not in the scan's key: the scan ID and every output stay 3.3.1's
    (--continue accepts the scan); a unit survey a caller supplies (or an older FiberHMM wrote) has no measure: null."""
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.runner import scan_id_of
    p = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    ds = [{'dataset_id': 'x', 'paths': [edge['first']]}]
    run_units(ds, p, modules=['peaks'], out=tmp_path / 'a', annotate=False, cores=1)
    m = json.loads((tmp_path / 'a' / 'manifest.json').read_text())
    seen = m['units']['max_terminal_gap_seen']
    assert m['units']['max_terminal_gap_seen_min_fp_quality'] == 0 and 'max_terminal_gap_seen' not in m
    assert 'max_terminal_gap_seen_calibration' not in m['units']          # peaks reads no records to calibrate
    assert sorted(seen) == sorted(u.unit_id for u in p[0])
    assert all(isinstance(v, int) and v >= 0 for v in seen.values())
    bare = dict(m, units={k: v for k, v in m['units'].items() if not k.startswith('max_terminal_gap_seen')})
    assert scan_id_of(bare) == m['scan_id'] == scan_id_of(m)
    run_units(ds, p, modules=['peaks'], out=tmp_path / 'a', annotate=False, cores=1, continue_run=True)
    assert json.loads((tmp_path / 'a' / 'manifest.json').read_text())['scan_id'] == m['scan_id']
    # a caller's survey is not measured here, even when it carries the key
    supplied = {u.unit_id: dict(records=1, callable={}, max_terminal_gap_seen=0) for u in p[0]}
    run_units(ds, p, modules=['peaks'], out=tmp_path / 'b', annotate=False, cores=1, unit_surveys=supplied)
    other = json.loads((tmp_path / 'b' / 'manifest.json').read_text())
    assert set(other['units']['max_terminal_gap_seen'].values()) == {None}


def _odd_null(seen, units, at, odd, length=1000):
    for unit_id, value in seen.items():
        hits = [n for n in odd if any(at[n] < b and at[n] + length > a for a, b in _reach(units, unit_id))]
        assert (value is None) == bool(hits), (unit_id, value, hits)


def test_max_terminal_gap_seen_is_null_where_a_read_filter_would_read_a_record_otherwise(tmp_path):
    """FiberBrowser's reuse requirement: a unit holding a record that any active read filter would read otherwise
    than a defaults scan (an MA FiberHMM cannot parse, a repeated section, an MA with no call group beside legacy
    calls) is not reusable (null), nor are its neighbours; a filtered scan already reads it so, and measures it."""
    from fiberhmm.scan.read_filters import gate_reads_differently
    ok_ma = {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [200, 200]}
    recs = [('ok', 0, '1000M', 100, ok_ma),
            ('unparsable', 0, '1000M', 8100, {'MA': 'garbage;nuc.Q:101-147', 'ns': [100], 'nl': [147]}),
            ('repeated', 0, '1000M', 12100, {'MA': '1000;nuc.Q:101-147;nuc.Q:801-147', 'AQ': [200, 200]}),
            ('empty_beside_legacy', 0, '1000M', 15100, {'MA': '1000;nuc.Q:', 'ns': [100, 800], 'nl': [147, 147]}),
            ('empty_alone', 0, '1000M', 3100, {'MA': '1000;nuc.Q:'}),
            # FiberBrowser's case: empty call groups beside legacy calls near both ends (peaks differ gated/ungated)
            ('empty_groups_legacy', 0, '1000M', 18100, {'MA': '1000;nuc.:;msp.:', 'ns': [20, 830], 'nl': [147, 147]})]
    path = _bam(tmp_path / 'odd.bam', recs)
    flags = {n: gate_reads_differently(r) for n, r in _records(path).items()}
    assert flags == dict(ok=False, unparsable=True, repeated=True, empty_beside_legacy=True, empty_alone=False,
                         empty_groups_legacy=True)
    manifest, units = _scan_gap_seen(path, tmp_path / 'scan', {})
    seen = manifest['units']['max_terminal_gap_seen']
    _odd_null(seen, units, {n: start for n, _f, _c, start, _t in recs},
              ('unparsable', 'repeated', 'empty_beside_legacy', 'empty_groups_legacy'))
    assert any(v is None for v in seen.values()) and any(isinstance(v, int) for v in seen.values())
    # a filtered scan reads every record the read track's way already: nothing to null for (its gaps are measured)
    filtered, _ = _scan_gap_seen(path, tmp_path / 'filtered', {'max_terminal_gap': 10_000_000})
    assert all(isinstance(v, int) for v in filtered['units']['max_terminal_gap_seen'].values())


def test_max_terminal_gap_seen_is_null_where_min_footprint_quality_empties_a_record(tmp_path):
    """A record Min footprint quality empties is left out at every Max gap: its unit (and neighbours) null; a clean
    unit gets its int. (A primary it empties is already left out by the policy's call rule, so it counts for
    nothing; a supplementary is kept, and Max gap hides it.)"""
    from fiberhmm.scan.reads import resolve_read_policy as resolve
    low = {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [20, 30]}
    recs = [('ok', 0, '1000M', 100, {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [200, 200]}),
            ('primary_low', 0, '1000M', 6100, low),
            ('supp_low', 0x800, '1000M', 12100, low)]
    path = _bam(tmp_path / 'q.bam', recs)
    policy = resolve({'filters': {'min_fp_quality': 100}})['filters']
    got = _records(path)
    assert not passes(got['primary_low'], policy) and passes(got['supp_low'], policy)
    manifest, units = _scan_gap_seen(path, tmp_path / 'scan', {'min_fp_quality': 100})
    assert manifest['units']['max_terminal_gap_seen_min_fp_quality'] == 100
    seen = manifest['units']['max_terminal_gap_seen']
    _odd_null(seen, units, {n: start for n, _f, _c, start, _t in recs}, ('supp_low',))
    assert seen['chrT:0-2000'] == seen['chrT:2000-4000'] == 100      # first call 100 bp in, last 53 bp from the end
    assert seen['chrT:4000-6000'] == 0                               # primary_low: left out by the policy


def test_max_terminal_gap_seen_covers_duplicates_shared_records_and_calibration(tmp_path):
    """Codex E11: the consensus loaders read duplicates the policy leaves out (measured); a record two files of one
    dataset both hold is replayed per file once any filter is on (null); nuc's calibration reads its own regions
    (units.max_terminal_gap_seen_calibration)."""
    near = {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [200, 200]}
    far = {'MA': '1000;nuc.Q:601-147', 'AQ': [200]}
    path = _bam(tmp_path / 'd.bam', [('near', 0, '1000M', 100, near), ('far_dup', 0x400, '1000M', 6100, far)])
    manifest, units = _scan_gap_seen(path, tmp_path / 'dup', {})
    seen = manifest['units']['max_terminal_gap_seen']
    assert seen['chrT:6000-8000'] == 600 and seen['chrT:0-2000'] == 100
    # the same record in two files of one dataset
    other = _bam(tmp_path / 'e.bam', [('near', 0, '1000M', 100, near)])
    manifest, units = _scan_gap_seen(path, tmp_path / 'two', {}, paths=[path, other])
    seen = manifest['units']['max_terminal_gap_seen']
    assert seen['chrT:0-2000'] is None and seen['chrT:2000-4000'] is None and seen['chrT:6000-8000'] == 600


def test_max_terminal_gap_seen_calibration_measures_the_calibration_regions(tmp_path, edge):
    """nuc calibrates on its own regions (data-wide by default, beyond the planned units): its records are measured
    on their own (units.max_terminal_gap_seen_calibration['nuc']), as a unit's are."""
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.reads import GapSurvey, resolve_read_policy as resolve
    p = plan({'chr1': 6000}, regions=[('chr1', 0, 2000)], unit_bp=2000, stride_bp=2000)
    run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], p, modules=['nuc'], out=tmp_path / 'n',
              annotate=False, cores=1)
    m = json.loads((tmp_path / 'n' / 'manifest.json').read_text())
    regions = json.loads((tmp_path / 'n' / 'nuc' / 'extra' / 'calibration.json').read_text())['regions']['x']
    gaps = GapSurvey(resolve({})['filters'])
    gaps.new_dataset(1)
    with pysam.AlignmentFile(edge['first']) as bam:
        for text in regions:
            chrom, _c, span = text.rpartition(':')
            a, _d, b = span.partition('-')
            for r in bam.fetch(chrom, int(a), int(b)):
                gaps.add(r)
    assert isinstance(gaps.value, int) and m['units']['max_terminal_gap_seen_calibration'] == {'nuc': gaps.value}


def test_max_terminal_gap_seen_measures_each_copy_of_a_merged_record(tmp_path):
    """Codex scan-reuse r1 H2: two records of one BAM with the same name, flag, position and CIGAR but other calls (a
    merged BAM) are measured each on its own: the unit's value is the larger gap, not the first copy's."""
    from fiberhmm.scan.reads import GapSurvey, resolve_read_policy as resolve
    near = {'MA': '1000;nuc.Q:101-147,801-147', 'AQ': [200, 200]}
    far = {'MA': '1000;nuc.Q:601-147', 'AQ': [200]}
    path = _bam(tmp_path / 'm.bam', [('same', 0, '1000M', 100, near), ('same', 0, '1000M', 100, far)])
    with pysam.AlignmentFile(path) as bam:
        assert [r.get_tag('MA') for r in bam.fetch('chrT', 0, 2000)] == [near['MA'], far['MA']]
    manifest, _units = _scan_gap_seen(path, tmp_path / 'scan', {})
    assert manifest['units']['max_terminal_gap_seen']['chrT:0-2000'] == 600
    gaps = GapSurvey(resolve({})['filters'])
    gaps.new_dataset(1)
    with pysam.AlignmentFile(path) as bam:
        for r in bam.fetch('chrT', 0, 2000):
            gaps.add(r, 0, path)
    assert gaps.value == 600


def test_max_terminal_gap_seen_is_null_where_nuc_reads_past_the_survey(tmp_path, edge):
    """Codex scan-reuse r1 H4: nuc reads records through zone_end + max(phase_window_bp, enrich_window_bp); a unit
    whose reach runs past what it and its planned neighbours surveyed (a BED or region unit) is null. Peaks alone, on
    the same unit, keeps its int; a genome grid under nuc keeps the values peaks gives it."""
    from fiberhmm.scan import plan, run_units
    with pysam.AlignmentFile(edge['first']) as bam:
        length = bam.get_reference_length('chr1')
    assert length > 2000 + 1200

    def seen(name, modules, **kw):
        p = plan({'chr1': length}, unit_bp=2000, stride_bp=2000, **kw)
        run_units([{'dataset_id': 'x', 'paths': [edge['first']]}], p, modules=modules, out=tmp_path / name,
                  annotate=False, cores=1)
        return json.loads((tmp_path / name / 'manifest.json').read_text())['units']['max_terminal_gap_seen']

    region = [('chr1', 0, 2000)]
    assert isinstance(seen('rp', ['peaks'], regions=region)['chr1:0-2000'], int)
    assert seen('rn', ['nuc'], regions=region)['chr1:0-2000'] is None
    grid = seen('gn', ['nuc'], genome=True)                  # neighbours cover the reach; the contig end bounds it
    assert grid == seen('gp', ['peaks'], genome=True) and any(isinstance(v, int) for v in grid.values())


# ------------------------------------------------------------------ the browser_defaults parameters preset
def test_browser_defaults_preset_by_name(tmp_path, edge):
    """`--parameters browser_defaults` loads the shipped preset (a file of that name wins); an unknown name is a
    usage error; FiberHMM's own defaults stay unfiltered."""
    from fiberhmm.scan.cli import main
    from fiberhmm.scan.presets import load_preset, preset_names
    preset = load_preset('browser_defaults')
    assert 'browser_defaults' in preset_names()
    assert preset == {'read_policy': {'filters': {'max_terminal_gap': 500, 'min_footprints': 5, 'uncalled': 'exclude'}}}
    assert 'filters' not in resolve_read_policy({}) or resolve_read_policy({})['filters'].get('max_terminal_gap') is None
    args = ['--bam', edge['first'], '--region', 'chr1:0-6000', '--modules', 'peaks', '--no-annotate']
    assert main(args + ['--parameters', 'browser_defaults', '-o', str(tmp_path / 'a')]) in (0, None)
    m = json.loads((tmp_path / 'a' / 'manifest.json').read_text())
    assert m['read_policy'] == resolve_read_policy(preset['read_policy'])
    (tmp_path / 'f.json').write_text(json.dumps(preset))
    assert main(args + ['--parameters', str(tmp_path / 'f.json'), '-o', str(tmp_path / 'b')]) in (0, None)
    assert json.loads((tmp_path / 'b' / 'manifest.json').read_text())['scan_id'] == m['scan_id']
    with pytest.raises(SystemExit):
        main(args + ['--parameters', 'no_such_preset', '-o', str(tmp_path / 'c')])


def test_browser_defaults_preset_is_the_browser_default_view_scan(tmp_path, monkeypatch):
    """Drift test against FiberBrowser: its default view plan hands FiberHMM exactly the preset as its parameters file,
    resolves the same read policy, and the scan its printed command makes has the preset's scan ID."""
    import os
    from test_scan_read_filters import _browser
    _browser()
    tests_dir = str(Path(os.environ['FIBERHMM_TEST_FIBERBROWSER']).parent / 'tests')
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from types import SimpleNamespace as NS
    from scan_fixtures import multi_locus_daf_bam
    from models.domain import Dataset
    from services.scan import planning
    from fiberhmm.scan.cli import main
    from fiberhmm.scan.presets import load_preset
    monkeypatch.setenv('FIBERBROWSER_SCAN_CACHE_DIR', str(tmp_path / 'cache'))
    bam = multi_locus_daf_bam(tmp_path / 'a.bam', seed=3, contig='chrT', length=140_000)
    st = NS(datasets={}, chroms=[NS(name='chrT', size=140_000)], performance={'effective': 'standard'})
    ds = Dataset('ds0', bam, label='DS0')
    st.datasets[ds.id] = ds
    plan = planning.build_plan(st, dict(datasets=sorted(st.datasets), scope='view', chrom='chrT', start=40_000,
                                        end=60_000, modules=['peaks'], workers=1))
    preset = load_preset('browser_defaults')
    assert plan['cli']['parameters'] == preset
    assert plan['read_policy'] == resolve_read_policy(preset['read_policy'])
    args = list(plan['cli']['args'][1:])
    i = args.index('--parameters')
    (tmp_path / 'scan_parameters.json').write_text(json.dumps(plan['cli']['parameters']))
    browser = args[:i + 1] + [str(tmp_path / 'scan_parameters.json')] + args[i + 2:]
    named = args[:i + 1] + ['browser_defaults'] + args[i + 2:]
    ids = []
    for name, argv in (('browser', browser), ('named', named)):
        o = argv.index('-o')
        argv = argv[:o + 1] + [str(tmp_path / name)] + argv[o + 2:]
        assert main(argv) in (0, None)
        ids.append(json.loads((tmp_path / name / 'manifest.json').read_text())['scan_id'])
    assert ids[0] == ids[1]
