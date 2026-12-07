"""FiberHMM 3.3.1: FiberBrowser's read-track filters in the scan read policy.

Gates:
- every new key defaults to 3.3.0 behaviour (the resolved policy, scan key and outputs are unchanged);
- each key's rule, its exemptions (QC-fail, supplementary) and its validation;
- a golden table: FiberBrowser's record rules (bam_tags.record_footprint_count / record_passes_call_rule,
  signal_evidence.record_keeps_signal, read_quality_filters.apply_quality_filters), worked by hand per record,
  agree with FiberHMM's read by read;
- the filters reach every module, in worker processes too, and are part of the scan key.
"""
from __future__ import annotations

import array
import json

import pytest

pysam = pytest.importorskip('pysam')

from fiberhmm.scan.reads import DEFAULT_READ_POLICY, passes, record_gate, resolve_read_policy

CONTIG, LENGTH = 'chrT', 20_000
HEADER = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': CONTIG, 'LN': LENGTH}],
          'CO': ['fiberhmm:coord=molecular'],
          'PG': [{'ID': 'fiberhmm-call', 'PN': 'fiberhmm-call', 'VN': '3.3.0', 'DS': 'coord=molecular'}]}
SIGNAL_CO = ('FIBERHMM-SIGNAL:v1:' + json.dumps({'tag_schema': 5, 'codes': {'background': 1, 'detectable': 0,
                                                                         'unclassified': -1, 'unscored': -2}}))


def _ma(length, **groups):
    parts = [str(length)]
    for head, ivs in groups.items():
        parts.append(head.replace('_', '.', 1) + ':' + ','.join(f'{s + 1}-{n}' for s, n in ivs))
    return ';'.join(parts)


def _me(status, structure=None):
    d = {'schema': 5, 'signal_status': status}
    if structure:
        d['structure'] = {'status': structure, 'score': 2.5}
    return json.dumps(d)


NUC6 = [(i * 160, 147) for i in range(6)]
# name, flag, cigar, tags; expected: (has calls, footprint count, count at min_fp_quality 100)
GOLDEN = [
    ('ma_nuc6', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6, msp_=[(147, 13)]), 'AQ': [200] * 6}, (True, 6, 6)),
    # nuc-first: the TF calls of a record with nucleosome calls do not count (the read track's footprints)
    ('ma_nuc3_tf4', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6[:3], tf_QQQ=[(600, 20), (650, 20), (700, 20), (800, 20)]),
                                 'AQ': [200] * 3 + [90, 255, 255] * 4}, (True, 3, 3)),
    # mixed nucleosome qualities: two reach 100
    ('ma_nuc_q', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6[:4]), 'AQ': [50, 250, 99, 100]}, (True, 4, 2)),
    # msp only: the footprints are the stretches between MSPs (3 here: 0-100, 200-400, 500-1000)
    ('ma_msp_only', 0, '1000M', {'MA': _ma(1000, msp_=[(100, 100), (400, 100)])}, (True, 3, 3)),
    ('legacy_ns5', 0, '1000M', {'ns': [0, 160, 320, 480, 640], 'nl': [147] * 5, 'nq': [10, 20, 200, 200, 200]},
     (True, 5, 3)),
    ('legacy_as_only', 0, '1000M', {'as': [100, 400], 'al': [100, 100]}, (True, 3, 3)),
    # TF-only MA: the MA footprint annotations count
    ('ma_tf_only', 0, '1000M', {'MA': _ma(1000, tf_QQQ=[(10, 20), (50, 20)]), 'AQ': [1, 1, 1, 1, 1, 1]},
     (True, 2, 2)),
    ('uncalled', 0, '1000M', {}, (False, 0, 0)),
    # an emptied group is no call (FiberBrowser read_has_footprint_calls), whatever the tag holds
    ('ma_empty_groups', 0, '1000M', {'MA': '1000;nuc.Q:;msp.:'}, (False, 0, 0)),
    ('dorado_ns_scalar', 0, '1000M', {'ns': 40000}, (False, 0, 0)),
    # soft clip: the two nucleosomes inside the 330 bp clip place nowhere on the reference
    ('softclip', 0, '330S670M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6}, (True, 4, 4)),
    # a reverse read, molecular frame: the same six calls
    ('reverse', 16, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6}, (True, 6, 6)),
    ('qcfail_uncalled', 0x200, '1000M', {}, (False, 0, 0)),
    ('supplementary_uncalled', 0x800, '1000M', {}, (False, 0, 0)),
]

# keep under each policy (FiberBrowser record_passes_call_rule, plus min_fp_quality dropping all-below records)
POLICIES = {
    'uncalled': {'uncalled': 'exclude'},
    'mf5': {'uncalled': 'exclude', 'min_footprints': 5},
    'mf3_q100': {'uncalled': 'exclude', 'min_footprints': 3, 'min_fp_quality': 100},
    'q201_only': {'min_fp_quality': 201},
    'mf1_include': {'min_footprints': 1},
}
EXPECTED_KEEP = {
    'uncalled': {n for n, *_r, (c, _k, _q) in GOLDEN if c} | {'qcfail_uncalled', 'supplementary_uncalled'},
    'mf5': {'ma_nuc6', 'legacy_ns5', 'reverse', 'qcfail_uncalled', 'supplementary_uncalled'},
    'mf3_q100': {'ma_nuc6', 'ma_nuc3_tf4', 'ma_msp_only', 'legacy_ns5', 'legacy_as_only', 'softclip', 'reverse',
                 'qcfail_uncalled', 'supplementary_uncalled'},
    # every called record keeps a call of quality >= 201 except ma_nuc_q (max 250 -> kept), ma_nuc3_tf4 and
    # legacy_ns5 (200: dropped); calls without a quality byte count (msp complements, TF-only)
    'q201_only': {n for n, *_r in GOLDEN} - {'ma_nuc6', 'ma_nuc3_tf4', 'legacy_ns5', 'softclip', 'reverse'},
    'mf1_include': {n for n, *_r, (c, k, _q) in GOLDEN if k >= 1} | {'qcfail_uncalled', 'supplementary_uncalled'},
}


def write_golden_bam(path, extra=(), header_extra=None):
    header = json.loads(json.dumps(HEADER))
    for k, v in (header_extra or {}).items():
        header.setdefault(k, []).extend(v) if isinstance(v, list) else header.__setitem__(k, v)
    with pysam.AlignmentFile(str(path) + '.u.bam', 'wb', header=header) as out:
        for i, (name, flag, cigar, tags, *_rest) in enumerate(list(GOLDEN) + list(extra)):
            a = pysam.AlignedSegment(out.header)
            a.query_name = name
            a.flag = flag
            a.reference_id = 0
            a.reference_start = 100 + 50 * i
            a.mapping_quality = 60
            a.cigarstring = cigar
            a.query_sequence = 'ACGT' * (a.infer_query_length() // 4) + 'A' * (a.infer_query_length() % 4)
            for tag, value in tags.items():
                if tag in ('AQ', 'nq', 'aq'):
                    a.set_tag(tag, array.array('B', value))
                elif isinstance(value, list):
                    a.set_tag(tag, array.array('I', value))
                else:
                    a.set_tag(tag, value)
            out.write(a)
    pysam.sort('-o', str(path), str(path) + '.u.bam')
    pysam.index(str(path))
    return str(path)


@pytest.fixture(scope='module')
def golden_bam(tmp_path_factory):
    return write_golden_bam(tmp_path_factory.mktemp('golden') / 'golden.bam')


def _records(path):
    with pysam.AlignmentFile(path) as bam:
        return {r.query_name: r for r in bam.fetch(until_eof=True)}


# ------------------------------------------------------------------ defaults and validation
def test_default_policy_is_330():
    for key, value in (('min_footprints', 0), ('uncalled', 'include'), ('min_fp_quality', 0), ('signal', {}),
                       ('quality', [])):
        assert DEFAULT_READ_POLICY['filters'][key] == value     # the browser's feature detection
    base = resolve_read_policy({})
    assert set(base['filters']) == {'min_mapq', 'secondary', 'supplementary', 'duplicates', 'chimeras', 'unmapped',
                                    'strand'}
    explicit = resolve_read_policy({'filters': {'min_footprints': 0, 'uncalled': 'include', 'min_fp_quality': 0,
                                                'signal': {'hideBackground': False}, 'quality': []}})
    assert explicit == base
    assert record_gate(DEFAULT_READ_POLICY['filters']) is None


@pytest.mark.parametrize('filters, message', [
    ({'min_footprints': -1}, 'read_policy.filters.min_footprints must be >= 0'),
    ({'min_footprints': 1.5}, 'min_footprints must be an integer'),
    ({'uncalled': 'hide'}, 'uncalled must be one of'),
    ({'min_fp_quality': 256}, 'min_fp_quality must be an integer from 0 to 255'),
    ({'signal': {'hideEverything': True}}, 'signal must map'),
    ({'signal': {'hideBackground': 1}}, 'signal must map'),
    ({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 'x'}]}, 'min_value must be a finite number'),
    ({'quality': [{'layer': 'fire', 'min_value': 3}]}, 'quality_name must be'),
    ({'quality': {'layer': 'fire'}}, 'must be a list'),
    ({'nonsense': 1}, 'unknown key'),
])
def test_validation(filters, message):
    with pytest.raises(ValueError, match=message.replace('(', r'\(')):
        resolve_read_policy({'filters': filters})


def test_canonical_forms():
    p = resolve_read_policy({'filters': {'signal': {'requireStructure': True, 'hideBackground': True,
                                                    'excludeUnscored': False},
                                         'quality': [{'layer': 'tf', 'quality_name': 'tq', 'min_value': 70.0},
                                                     {'layer': 'fire', 'quality_name': 'aq', 'min_value': 0},
                                                     {'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}})
    assert p['filters']['signal'] == {'hideBackground': True, 'requireStructure': True}
    assert p['filters']['quality'] == [{'layer': 'fire', 'min_value': 230, 'quality_name': 'aq'},
                                       {'layer': 'tf', 'min_value': 70, 'quality_name': 'tq'}]


# ------------------------------------------------------------------ the golden table
def test_golden_counts(golden_bam):
    from fiberhmm.io.annotation_frame import ma_group_frame_of
    from fiberhmm.scan.read_filters import record_footprint_count, record_has_calls
    recs = _records(golden_bam)
    for name, _f, _c, _t, (called, count, count_q) in GOLDEN:
        r = recs[name]
        frame = ma_group_frame_of(r.header)
        assert record_has_calls(r) is called, name
        assert record_footprint_count(r, frame) == count, name
        assert record_footprint_count(r, frame, 100) == count_q, name


@pytest.mark.parametrize('policy', sorted(POLICIES))
def test_golden_keep(golden_bam, policy):
    filters = resolve_read_policy({'filters': POLICIES[policy]})['filters']
    kept = {n for n, r in _records(golden_bam).items() if passes(r, filters)}
    assert kept == EXPECTED_KEEP[policy]


def test_exemptions_are_qcfail_and_supplementary(golden_bam):
    filters = resolve_read_policy({'filters': {'uncalled': 'exclude', 'min_footprints': 100,
                                               'min_fp_quality': 255}})['filters']
    kept = {n for n, r in _records(golden_bam).items() if passes(r, filters)}
    assert kept == {'qcfail_uncalled', 'supplementary_uncalled'}


# ------------------------------------------------------------------ signal
SIGNAL_RECORDS = [
    ('sig_background', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': 1, 'me': _me('background')}),
    ('sig_detectable', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': 0,
                                    'me': _me('detectable', 'supported')}),
    ('sig_detectable_nostructure', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': 0,
                                                'me': _me('detectable')}),
    ('sig_unscored', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': -2, 'me': _me('unscored')}),
    ('sig_inconsistent', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': 1,
                                      'me': _me('detectable')}),
    ('sig_code_only', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6), 'AQ': [200] * 6, 'bg': 1}),
]
SIGNAL_EXPECTED = {
    # status: background, detectable(+structure), detectable, unscored, unknown, background (bg + provenance)
    'hideBackground': {'sig_detectable', 'sig_detectable_nostructure', 'sig_unscored', 'sig_inconsistent'},
    'excludeUnscored': {'sig_background', 'sig_detectable', 'sig_detectable_nostructure', 'sig_code_only'},
    'requireDetectable': {'sig_detectable', 'sig_detectable_nostructure'},
    'requireStructure': {'sig_detectable'},
}


@pytest.mark.parametrize('predicate', sorted(SIGNAL_EXPECTED))
def test_signal_predicates(tmp_path, predicate):
    path = write_golden_bam(tmp_path / 's.bam', SIGNAL_RECORDS, {'CO': [SIGNAL_CO]})
    filters = resolve_read_policy({'filters': {'signal': {predicate: True}}})['filters']
    kept = {n for n, r in _records(path).items() if n.startswith('sig_') and passes(r, filters)}
    assert kept == SIGNAL_EXPECTED[predicate]


def test_signal_without_provenance_reads_record_tags_only(tmp_path):
    """No FIBERHMM-SIGNAL header: a bg code without me has no schema, so its status is unknown."""
    path = write_golden_bam(tmp_path / 's.bam', SIGNAL_RECORDS)
    filters = resolve_read_policy({'filters': {'signal': {'hideBackground': True}}})['filters']
    kept = {n for n, r in _records(path).items() if n.startswith('sig_') and passes(r, filters)}
    assert kept == SIGNAL_EXPECTED['hideBackground'] | {'sig_code_only'}


# ------------------------------------------------------------------ quality gates
def _gated(record, gates, path=None):
    gate = record_gate({'quality': gates})
    gate.transform(record, path)
    return record


def test_quality_nuc_nq_drops_calls_and_keeps_aq_an_aligned(golden_bam):
    r = _records(golden_bam)['ma_nuc3_tf4']
    r.set_tag('AN', ','.join(f'a{i}' for i in range(7)))
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 201}])
    assert r.get_tag('MA') == '1000;nuc.Q:;tf.QQQ:601-20,651-20,701-20,801-20'
    assert list(r.get_tag('AQ')) == [90, 255, 255] * 4
    assert r.get_tag('AN') == 'a3,a4,a5,a6'


def test_quality_tf_tq_and_targeted_missing_name_fails_closed(golden_bam):
    r = _gated(_records(golden_bam)['ma_nuc3_tf4'], [{'layer': 'tf', 'quality_name': 'tq', 'min_value': 100}])
    assert r.get_tag('MA') == '1000;nuc.Q:1-147,161-147,321-147;tf.QQQ:'
    assert list(r.get_tag('AQ')) == [200] * 3
    # a gate on a quality the layer does not carry removes the layer's calls (FiberBrowser fails closed) ...
    r = _gated(_records(golden_bam)['ma_nuc3_tf4'], [{'layer': 'tf', 'quality_name': 'zz', 'min_value': 1}])
    assert r.get_tag('MA').endswith(';tf.QQQ:')
    # ... a wildcard gate skips such layers
    r = _gated(_records(golden_bam)['ma_nuc3_tf4'], [{'layer': '*', 'quality_name': 'zz', 'min_value': 1}])
    assert r.get_tag('MA') == _records(golden_bam)['ma_nuc3_tf4'].get_tag('MA')


def test_quality_legacy_nq(golden_bam):
    r = _gated(_records(golden_bam)['legacy_ns5'], [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}])
    assert list(r.get_tag('ns')) == [320, 480, 640] and list(r.get_tag('nq')) == [200, 200, 200]


def test_quality_fire_on_a_fire_file(tmp_path):
    """fibertools 0.13 FIRE (a fire.Q group): each MSP's FIRE score is its matching fire element's (else 0), and an
    aq gate keeps the MSPs whose score reaches it. On a file without FIRE scores the gate does nothing."""
    msps = [(100, 60), (300, 60), (500, 60)]
    rec = ('fire', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6[:1], msp_=msps, fire_Q=[(100, 60), (500, 61)]),
                                'AQ': [200, 240, 100]})
    path = write_golden_bam(tmp_path / 'f.bam', [rec])
    r = _records(path)['fire']
    gate = record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [path])
    gate.transform(r)
    assert r.get_tag('MA') == '1000;nuc.Q:1-147;msp.:101-60;fire.Q:101-60'
    assert list(r.get_tag('AQ')) == [200, 240]
    plain = write_golden_bam(tmp_path / 'p.bam', [('plain', 0, '1000M', {'MA': _ma(1000, msp_=msps)})])
    r = _records(plain)['plain']
    before = r.get_tag('MA')
    record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [plain]).transform(r)
    assert r.get_tag('MA') == before


# ------------------------------------------------------------------ scans
def _scan(tmp_path, name, filters=None, modules=('peaks',), cores=1, path=None, **kw):
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.testing import write_synthetic_bam
    path = path or str(tmp_path / 'syn.bam')
    if not (tmp_path / 'syn.bam').exists() and path == str(tmp_path / 'syn.bam'):
        write_synthetic_bam(path, length=60_000)
    units = plan({'chrS': 60_000}, genome=True, unit_bp=20_000, stride_bp=20_000)
    out = tmp_path / name
    run_units([{'dataset_id': 'x', 'paths': [path]}], units, modules=list(modules), out=out, annotate=False,
              read_policy={'filters': filters} if filters else None, cores=cores, **kw)
    return out


def test_scan_key_and_manifest_carry_the_filters(tmp_path):
    from fiberhmm.scan.runner import ScanRefused
    a = _scan(tmp_path, 'a')
    b = _scan(tmp_path, 'b', {'min_footprints': 0, 'uncalled': 'include', 'signal': {}, 'quality': []})
    c = _scan(tmp_path, 'c', {'min_footprints': 56, 'uncalled': 'exclude'})
    ma, mb, mc = (json.loads((d / 'manifest.json').read_text()) for d in (a, b, c))
    assert ma['scan_id'] == mb['scan_id'] and ma['read_policy'] == mb['read_policy']
    assert mc['scan_id'] != ma['scan_id']
    assert mc['read_policy']['filters']['min_footprints'] == 56
    assert (a / 'peaks' / 'hits.tsv.bgz').read_bytes() == (b / 'peaks' / 'hits.tsv.bgz').read_bytes()
    with pytest.raises(ScanRefused, match='read policy'):
        _scan(tmp_path, 'c', {'min_footprints': 60, 'uncalled': 'exclude'}, continue_run=True)


def test_filters_change_module_inputs_in_workers(tmp_path):
    """peaks and nuc read fewer records under min_footprints, the same with one process or several."""
    from fiberhmm.scan.tables import read_all
    base = _scan(tmp_path, 'base')
    one = _scan(tmp_path, 'one', {'min_footprints': 56, 'uncalled': 'exclude'})
    two = _scan(tmp_path, 'two', {'min_footprints': 56, 'uncalled': 'exclude'}, cores=3)
    for f in ('peaks/hits.tsv.bgz', 'peaks/values.tsv.bgz', 'callable.tsv.bgz'):
        assert read_all(one / f) == read_all(two / f), f
    assert read_all(base / 'callable.tsv.bgz') != read_all(one / 'callable.tsv.bgz')
    assert read_all(base / 'peaks/values.tsv.bgz') != read_all(one / 'peaks/values.tsv.bgz')
    s_base = json.loads((base / 'manifest.json').read_text())
    s_one = json.loads((one / 'manifest.json').read_text())
    assert s_base['scan_id'] != s_one['scan_id']


def test_peaks_rows_follow_the_gate(tmp_path):
    from fiberhmm.scan.peaks_reads import compact_rows
    from fiberhmm.scan.testing import write_synthetic_bam
    path = write_synthetic_bam(tmp_path / 's.bam', length=60_000)
    gate = record_gate({'min_footprints': 56, 'uncalled': 'exclude'})
    with pysam.AlignmentFile(path) as bam:
        every = compact_rows(bam, 'chrS', 20_000, 30_000, row_rule='records')
    with pysam.AlignmentFile(path) as bam:
        some = compact_rows(bam, 'chrS', 20_000, 30_000, row_rule='records', record_gate=gate)
    with pysam.AlignmentFile(path) as bam:
        keep = {r.query_name for r in bam.fetch('chrS', 20_000, 30_000) if gate.keeps(r)}
    assert 0 < len(some) < len(every)
    assert {r['id'] for r in some} == {r['id'] for r in every} & keep


def test_consensus_loader_follows_the_gate(tmp_path):
    """fp/nfr's loader (consensus load_bam_payload): records the gate drops are not evidence units."""
    from fiberhmm.inference.consensus.bam import load_bam_payload
    from fiberhmm.scan.testing import write_daf_locus_bam
    path = write_daf_locus_bam(tmp_path / 'locus.bam')
    ds = [dict(dataset_id='x', paths=[path])]
    region = dict(chrom='chr1', start=500, end=5000)
    with pysam.AlignmentFile(path) as bam:
        from fiberhmm.io.annotation_frame import ma_group_frame_of
        from fiberhmm.scan.read_filters import record_footprint_count
        counts = sorted(record_footprint_count(r, ma_group_frame_of(r.header)) for r in bam.fetch())
    threshold = counts[len(counts) // 2]
    gate = record_gate({'min_footprints': threshold}, [path])
    full = load_bam_payload(ds, region)
    some = load_bam_payload(ds, region, record_gate=gate)
    n_full = sum(len(s['units']) for s in full['strata'])
    n_some = sum(len(s['units']) for s in some['strata'])
    assert 0 < n_some < n_full
