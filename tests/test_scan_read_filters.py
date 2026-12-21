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
import math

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
                if tag in ('AQ', 'nq', 'aq') and isinstance(value, list):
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
    # the order stands (FiberBrowser's footprint nq gate is the first one); inactive gates leave
    assert p['filters']['quality'] == [{'layer': 'tf', 'min_value': 70, 'quality_name': 'tq'},
                                       {'layer': 'fire', 'min_value': 230, 'quality_name': 'aq'}]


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
    """peaks and the callable territory read fewer records under min_footprints, the same with one process or
    several. (The synthetic BAM gives nuc no calibration molecules; every module is asserted on its own on the DddA
    locus: test_each_key_reaches_the_modules_in_workers.)"""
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


# ------------------------------------------------------------------ every key through every module, in workers
def _locus_variant(src, dst):
    """The DddA locus with per-call qualities (nuc.Q nq, tf.QQQ tq/el/er) and schema 5 signal annotations."""
    import random
    rng = random.Random(7)
    with pysam.AlignmentFile(src) as bam:
        header = bam.header.to_dict()
        header.setdefault('CO', []).append(SIGNAL_CO)
        records = list(bam.fetch(until_eof=True))
    with pysam.AlignmentFile(str(dst), 'wb', header=header) as out:
        for i, r in enumerate(records):
            a = pysam.AlignedSegment.fromstring(r.to_string(), out.header)
            parts, aq = a.get_tag('MA').split(';'), []
            for k, part in enumerate(parts[1:], 1):
                head, body = part.split(':', 1)
                n = len([t for t in body.split(',') if t])
                if head == 'nuc.':
                    parts[k] = 'nuc.Q:' + body
                    aq += [rng.choice((40, 120, 220)) for _ in range(n)]
                elif head == 'tf.':
                    parts[k] = 'tf.QQQ:' + body
                    aq += [b for _ in range(n) for b in (rng.choice((30, 200)), 255, 255)]
            a.set_tag('MA', ';'.join(parts))
            a.set_tag('AQ', array.array('B', aq))
            status = ('background', 'detectable', 'detectable')[i % 3]
            a.set_tag('bg', 1 if status == 'background' else 0)
            a.set_tag('me', _me(status, 'supported' if i % 2 else None))
            out.write(a)
    pysam.index(str(dst))
    return str(dst)


@pytest.fixture(scope='module')
def locus_variant(tmp_path_factory):
    from fiberhmm.scan.testing import write_daf_locus_bam
    d = tmp_path_factory.mktemp('variant')
    return _locus_variant(write_daf_locus_bam(d / 'locus.bam'), d / 'variant.bam')


def _locus_scan(out, path, filters=None, cores=1, annotate=False):
    from fiberhmm.scan import plan, run_units
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    params = {'nfr': {'nfr': {'bootstrap': 0, 'kmax': 3, 'splits': 2}}}
    run_units([{'dataset_id': 'x', 'paths': [path]}], units, modules=['fp', 'nfr', 'peaks', 'nuc'], params=params,
              out=out, annotate=annotate, read_policy={'filters': filters} if filters else None, cores=cores)
    return out


def _tables(d):
    from fiberhmm.scan.tables import read_all
    return {str(p.relative_to(d)): read_all(p) for p in sorted(d.rglob('*.tsv.bgz')) if 'work' not in p.parts}


@pytest.fixture(scope='module')
def locus_default(tmp_path_factory, locus_variant):
    out = tmp_path_factory.mktemp('scans') / 'default'
    return _locus_scan(out, locus_variant)


# The modules each key must change on the locus (audit 63 A-M7: every module asserted on its own, not "some table
# changed"). Keys that drop records change every module and the callable territory; quality keys change the
# modules that read the gated calls (fp finds TF footprints in the deamination lattice, not in MA calls: its loader's
# quality propagation is asserted in test_quality_keys_reach_the_consensus_loader).
EVERY = ('callable', 'fp', 'nfr', 'nuc', 'peaks')
CALLS = ('nfr', 'nuc', 'peaks')
# uncalled alone: peaks, nuc and the callable territory never read an uncalled record; the consensus loaders (fp,
# nfr) do, unless the policy leaves them out
UNCALLED_CHANGES = ('fp', 'nfr')


@pytest.mark.parametrize('filters,modules', [
    ({'min_fp_quality': 200}, CALLS),
    ({'signal': {'hideBackground': True}}, EVERY),
    ({'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100},
                  {'layer': 'tf', 'quality_name': 'tq', 'min_value': 100}]}, CALLS),
    ({'min_footprints': 20, 'uncalled': 'exclude'}, EVERY),
], ids=['min_fp_quality', 'signal', 'quality', 'min_footprints'])
def test_each_key_reaches_the_modules_in_workers(tmp_path, locus_variant, locus_default, filters, modules):
    one = _locus_scan(tmp_path / 'one', locus_variant, filters)
    many = _locus_scan(tmp_path / 'many', locus_variant, filters, cores=3)
    assert _tables(one) == _tables(many)
    base = _tables(locus_default)
    mine = _tables(one)
    changed = {k.split('/')[0].replace('.tsv.bgz', '') for k in base if base[k] != mine.get(k)}
    assert set(modules) <= changed, (filters, sorted(changed))
    m0, m1 = (json.loads((d / 'manifest.json').read_text()) for d in (locus_default, one))
    assert m0['scan_id'] != m1['scan_id']
    for key, value in filters.items():
        assert m1['read_policy']['filters'][key] == value


def test_uncalled_alone_reaches_the_modules_in_workers(tmp_path, locus_variant):
    """A-M7: ``uncalled`` on its own (no Min footprints beside it) reaches every module, in one process and in
    workers: a quarter of the locus's records lose their calls, and excluding them changes the scan."""
    src = tmp_path / 'uncalled.bam'
    with pysam.AlignmentFile(locus_variant) as bam:
        header = bam.header.to_dict()
        records = list(bam.fetch(until_eof=True))
    with pysam.AlignmentFile(str(src), 'wb', header=header) as out:
        for i, r in enumerate(records):
            a = pysam.AlignedSegment.fromstring(r.to_string(), out.header)
            if i % 4 == 0:
                a.set_tag('MA', a.get_tag('MA').split(';')[0])
                a.set_tag('AQ', None)
            out.write(a)
    pysam.index(str(src))
    filters = {'uncalled': 'exclude'}
    base = _tables(_locus_scan(tmp_path / 'default', str(src)))
    one = _locus_scan(tmp_path / 'one', str(src), filters)
    many = _locus_scan(tmp_path / 'many', str(src), filters, cores=3)
    assert _tables(one) == _tables(many)
    mine = _tables(one)
    changed = {k.split('/')[0].replace('.tsv.bgz', '') for k in base if base[k] != mine.get(k)}
    assert set(UNCALLED_CHANGES) <= changed, sorted(changed)


def test_quality_keys_reach_the_consensus_loader(locus_variant):
    """fp and nfr's evidence loader reads the gated calls: the nq gate removes nucleosome intervals there."""
    from fiberhmm.inference.consensus.bam import load_bam_payload
    ds = [dict(dataset_id='x', paths=[locus_variant])]
    region = dict(chrom='chr1', start=500, end=5000)

    def nucs(gate=None):
        payload = load_bam_payload(ds, region, record_gate=gate)
        return sum(len(u['raw_nuc_intervals']) for s in payload['strata'] for u in s['units'])
    full = nucs()
    for filters in ({'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}]}, {'min_fp_quality': 200}):
        assert nucs(record_gate(filters, [locus_variant])) < full, filters


def test_quality_keys_reach_every_module_loader(tmp_path, locus_variant, monkeypatch):
    """Every module's own record loader gets the policy's gate: fp and nfr through load_bam_payload, nuc through
    its calibration and molecule filter, peaks through compact_rows (A-M7: fp's tables need not change on this
    locus, so its loader is asserted directly)."""
    import sys
    from fiberhmm.inference.consensus import bam as cbam
    from fiberhmm.scan import peaks_reads
    seen = []
    real_load, real_rows = cbam.load_bam_payload, peaks_reads.compact_rows

    def load(*a, **k):
        gate = k.get('record_gate')
        seen.append((sys._getframe(1).f_globals['__name__'], gate.receipt() if gate is not None else None))
        return real_load(*a, **k)

    def rows(*a, **k):
        gate = k.get('record_gate')
        seen.append(('peaks', gate.receipt() if gate is not None else None))
        return real_rows(*a, **k)
    monkeypatch.setattr(cbam, 'load_bam_payload', load)
    monkeypatch.setattr(peaks_reads, 'compact_rows', rows)
    filters = {'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}]}
    _locus_scan(tmp_path / 's', locus_variant, filters)
    want = {'quality': filters['quality']}
    by = {}
    for who, receipt in seen:
        by.setdefault(who.rsplit('.', 1)[-1], set()).add(json.dumps(receipt, sort_keys=True))
    for who in ('fp', 'nfr', 'peaks'):
        assert by.get(who) == {json.dumps(want, sort_keys=True)}, (who, by)


def test_annotated_bam_keeps_the_source_calls(tmp_path, locus_variant):
    """Quality gates change what the modules read, never the source record an annotated BAM carries."""
    out = _locus_scan(tmp_path / 'ann', locus_variant,
                      {'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}]}, annotate=True)
    bams = [p for p in out.rglob('*.bam') if 'work' not in p.parts]
    assert bams
    with pysam.AlignmentFile(locus_variant) as src:
        source = {r.query_name: r for r in src.fetch(until_eof=True)}
    derived = 0
    for path in bams:
        with pysam.AlignmentFile(str(path)) as bam:
            for r in bam.fetch(until_eof=True):
                s = source[r.query_name]
                ma, src_ma = r.get_tag('MA').split(';'), s.get_tag('MA').split(';')
                assert ma[:len(src_ma)] == src_ma                      # the source groups, unchanged and first
                assert list(r.get_tag('AQ'))[:len(s.get_tag('AQ'))] == list(s.get_tag('AQ'))
                derived += len(ma) > len(src_ma)
    assert derived


# ------------------------------------------------------------------ live FiberBrowser parity (optional)
def _browser():
    import os
    import sys
    from pathlib import Path
    base = os.environ.get('FIBERHMM_TEST_FIBERBROWSER')
    if not base or not Path(base, 'services', 'bam_tags.py').is_file():
        pytest.skip('set FIBERHMM_TEST_FIBERBROWSER to a FiberBrowser browser/ directory')
    if base not in sys.path:
        sys.path.insert(0, base)


def test_live_browser_record_rules(tmp_path, golden_bam):
    """FiberBrowser's own record rules on the golden records, the signal records and the locus."""
    import itertools
    _browser()
    from services import bam_tags as bt, signal_evidence as se
    from fiberhmm.io.annotation_frame import ma_group_frame_of
    from fiberhmm.scan.read_filters import (keeps_signal, passes_call_rule, record_footprint_count,
                                            record_has_calls, signal_header)
    from fiberhmm.scan.testing import write_daf_locus_bam, write_synthetic_bam
    paths = [golden_bam, write_golden_bam(tmp_path / 's.bam', SIGNAL_RECORDS, {'CO': [SIGNAL_CO]}),
             write_golden_bam(tmp_path / 'n.bam', SIGNAL_RECORDS),
             write_synthetic_bam(tmp_path / 'syn.bam', length=60_000),
             _locus_variant(write_daf_locus_bam(tmp_path / 'l.bam'), tmp_path / 'v.bam')]
    for path in paths:
        with pysam.AlignmentFile(path) as bam:
            prov_fh, prov_fb = signal_header(bam.header), se.signal_header(bam.header)
            for r in bam.fetch(until_eof=True):
                frame = ma_group_frame_of(r.header)
                assert record_has_calls(r) == bt.read_has_footprint_calls(r)
                for q in (0, 100, 201):
                    assert record_footprint_count(r, frame, q) == bt.record_footprint_count(r, q)
                # min_fp_quality without a threshold is FiberHMM's addition (records with no call reaching it
                # are dropped, as the read track draws none of their footprints): compared with a threshold
                for hide, mf, q in itertools.product((False, True), (0, 1, 3, 5, 56), (0, 100)):
                    q = q if mf else 0
                    assert passes_call_rule(r, frame, uncalled='exclude' if hide else 'include', min_footprints=mf,
                                            min_fp_quality=q) == bt.record_passes_call_rule(r, hide, mf, q)
                for key in se.FILTER_KEYS:
                    with se.signal_filters_for_request({key: True}):
                        want = se.record_keeps_signal(r, prov_fb)
                    assert keeps_signal(r, {key: True}, prov_fh) == want


QUALITY_RECORDS = [
    ('nucQ', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6, msp_=[(147, 13), (307, 13)]), 'AQ': [50, 100, 150, 200, 250, 255]}),
    ('nucQQQ', 16, '1000M', {'MA': _ma(1000, nuc_QQQ=NUC6[:3], tf_QQQ=[(600, 20), (700, 20)]),
                             'AQ': [50, 10, 250, 200, 250, 10, 255, 1, 1, 90, 255, 100, 130, 10, 250]}),
    ('tfonly', 0, '1000M', {'MA': _ma(1000, tf_QQQ=[(100, 20), (300, 20), (500, 30)]),
                            'AQ': [50, 255, 255, 150, 100, 200, 250, 250, 250]}),
    ('fire', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6[:2], msp_=[(400, 60), (600, 60), (800, 60)],
                                    fire_Q=[(400, 60), (800, 61)]), 'AQ': [200, 200, 240, 100]}),
    ('shortaq', 0, '1000M', {'MA': _ma(1000, nuc_Q=NUC6[:3]), 'AQ': [200]}),
    ('msponly', 0, '1000M', {'MA': _ma(1000, msp_=[(100, 60), (400, 60)])}),
    ('legacy_asonly', 0, '1000M', {'as': [147, 307], 'al': [13, 13], 'aq': [240, 10]}),
    ('legacy', 0, '1000M', {'ns': [0, 160, 320], 'nl': [147, 147, 147], 'nq': [50, 150, 250], 'as': [147, 307],
                            'al': [13, 13]}),
]
QUALITY_GATES = {
    'nq150': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 150}],
    'tq100': [{'layer': 'tf', 'quality_name': 'tq', 'min_value': 100}],
    'el200': [{'layer': 'tf', 'quality_name': 'el', 'min_value': 200}],
    'star_tq': [{'layer': '*', 'quality_name': 'tq', 'min_value': 100}],
    'fire230': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}],
    'tf_missing': [{'layer': 'tf', 'quality_name': 'zz', 'min_value': 5}],
    'nuc_lq': [{'layer': 'nuc', 'quality_name': 'lq', 'min_value': 100}],
}
# Declared differences, per FiberBrowser layer (its footprints always agree):
# - a nuc.Q group (one byte, which FiberBrowser's layer parser names q0) under an nq gate: FiberBrowser's nuc
#   *layer* fails closed (empty) while its footprints keep the calls reaching nq; FiberHMM keeps those calls;
# - an MSP-only record under an MSP/FIRE gate: its footprints are the stretches between MSPs, so FiberHMM does not
#   gate the MSPs (FiberBrowser hides them in its msp layer only).
# - gates on the nuc layer other than nq: FiberBrowser filters the nucleosome layer's display but not the read's
#   footprints, which are what every module reads, so FiberHMM leaves the nucleosome calls whole.
QUALITY_DECLARED = {('nq150', 'nucQ', 'nuc'), ('nq150', 'fire', 'nuc'), ('nq150', 'shortaq', 'nuc'),
                    ('fire230', 'msponly', 'msp')} | {('nuc_lq', n, 'nuc') for n, *_r in QUALITY_RECORDS}


@pytest.mark.parametrize('gates', sorted(QUALITY_GATES))
def test_live_browser_quality_gates(tmp_path, gates):
    """Records gated by FiberHMM and loaded by FiberBrowser unfiltered show what FiberBrowser shows with its
    quality filters: the same footprints and the same layer intervals (bar QUALITY_DECLARED)."""
    import copy
    _browser()
    from services.compact_read_loader import build_compact_reads_from_bam
    from services.read_quality_filters import apply_quality_filters
    path = write_golden_bam(tmp_path / 'q.bam', [])
    path = tmp_path / 'base.bam'
    with pysam.AlignmentFile(str(path) + '.u', 'wb', header=HEADER) as out:
        for i, (name, flag, cigar, tags) in enumerate(QUALITY_RECORDS):
            a = pysam.AlignedSegment(out.header)
            a.query_name, a.flag, a.reference_id, a.reference_start = name, flag, 0, 100 + 10 * i
            a.mapping_quality, a.cigarstring, a.query_sequence = 60, cigar, 'ACGT' * 250
            for tag, value in tags.items():
                a.set_tag(tag, array.array('B', value) if tag in ('AQ', 'nq', 'aq') else
                          (array.array('I', value) if isinstance(value, list) else value))
            out.write(a)
    pysam.sort('-o', str(path), str(path) + '.u')
    pysam.index(str(path))

    def load(p):
        return {r['id']: r for r in build_compact_reads_from_bam(str(p), CONTIG, 0, 2000, spanning_only=False,
                                                                 include_layers=True, hide_terminal_gaps=False,
                                                                 infer_legacy_layers=False)}

    def view(r):
        return (sorted(tuple(iv[:2]) for iv in r.get('intervals') or [] if iv[2] > 0),
                {k: sorted(tuple(iv[:2]) for iv in v.get('intervals') or [])
                 for k, v in (r.get('layers') or {}).items() if v.get('intervals')})
    want = {k: view(apply_quality_filters(copy.deepcopy(v), QUALITY_GATES[gates])) for k, v in load(path).items()}
    gate = record_gate({'quality': QUALITY_GATES[gates]}, [str(path)])
    with pysam.AlignmentFile(str(path)) as bam:
        records = list(bam.fetch(until_eof=True))
        header = bam.header.to_dict()
    for r in records:
        gate.transform(r, str(path))
    gated = tmp_path / 'gated.bam'
    with pysam.AlignmentFile(str(gated), 'wb', header=header) as out:
        for r in records:
            out.write(r)
    pysam.index(str(gated))
    got = {k: view(v) for k, v in load(gated).items()}
    assert set(got) == set(want)
    for name in want:
        assert got[name][0] == want[name][0], name
        layers = set(got[name][1]) | set(want[name][1])
        for layer in layers:
            if (gates, name, layer) in QUALITY_DECLARED:
                continue
            assert got[name][1].get(layer) == want[name][1].get(layer), (name, layer)


# ------------------------------------------------------------------ 3.3.0 golden: the default policy is unchanged
GOLDEN_330 = __import__('pathlib').Path(__file__).parent / 'data' / 'scan_default_golden_330.json'


def _same_field(a: str, b: str) -> bool:
    """Equal text, or two floats equal to 1e-9 relative: the 3.3.0 golden was written with numpy 1.26, and other
    numpy/scipy builds (numpy 2.x, scipy 1.17) round spectral scores differently in the last bit."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.parametrize('explicit', [False, True], ids=['no_policy', 'explicit_defaults'])
def test_default_policy_tables_equal_330(tmp_path, explicit):
    """A default-policy scan of the real-tool fixtures gives 3.3.0's tables, row for row and field for field, and
    its read policy, whether the new keys are absent or given at their defaults (as FiberBrowser sends them)."""
    import gzip
    import io
    from contextlib import redirect_stdout
    from pathlib import Path
    from fiberhmm.scan.cli import main
    golden = json.loads(GOLDEN_330.read_text())
    fix = Path(__file__).parent / 'fixtures'
    bams = {'fh321_ft13': fix / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.13_fire.bam',
            'fh300': fix / 'fibertools_frame' / 'fiberhmm3.0.0_call.bam'}
    params = tmp_path / 'p.json'
    params.write_text(json.dumps({'read_policy': {'filters': {'min_footprints': 0, 'uncalled': 'include',
                                                              'min_fp_quality': 0, 'signal': {}, 'quality': []}}}))
    for name, bam in bams.items():
        d = tmp_path / name
        with redirect_stdout(io.StringIO()):
            assert main(['--bam', str(bam), '--genome', '--modules', 'fp,nfr,peaks,nuc', '--chemistry', 'hia5-pacbio',
                         '--no-annotate', '--cores', '2', '-o', str(d)] + (['--parameters', str(params)] if explicit
                                                                            else [])) == 0
        manifest = json.loads((d / 'manifest.json').read_text())
        assert manifest['read_policy'] == golden[name]['read_policy']
        tables = {str(p.relative_to(d)): gzip.decompress(p.read_bytes()).decode().splitlines()
                  for p in sorted(d.rglob('*.tsv.bgz')) if 'work' not in p.parts}
        assert set(tables) == set(golden[name]['tables']), name
        for table, want in golden[name]['tables'].items():
            got = tables[table]
            assert len(got) == len(want), (name, table)
            for i, (g, w) in enumerate(zip(got, want)):
                gf, wf = g.split('\t'), w.split('\t')
                assert len(gf) == len(wf) and all(_same_field(a, b) for a, b in zip(gf, wf)), \
                    (name, table, i, g, w)


# ------------------------------------------------------------------ audit round 1
def _one(tmp_path, tags, name='r', flag=0, header_extra=None):
    path = write_golden_bam(tmp_path / f'{name}.bam', [(name, flag, '1000M', tags)], header_extra)
    return path, _records(path)[name]


def test_nq_gate_leaves_the_span_unmeasured_in_peaks_rows(tmp_path):
    """FiberBrowser removes a gated footprint from the read's tiling: no gap tile bridges its span."""
    from fiberhmm.scan.peaks_reads import compact_rows
    nucs = [(100, 147), (300, 147), (500, 147)]
    path, _r = _one(tmp_path, {'MA': _ma(1000, nuc_Q=nucs), 'AQ': [200, 20, 200]})
    gate = record_gate({'quality': [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}]}, [path])
    with pysam.AlignmentFile(path) as bam:
        rows = compact_rows(bam, CONTIG, 0, 2000, record_gate=gate, hide_terminal_gaps=False,
                            short_terminal_footprint_bp=0)
    tiles = next(r for r in rows if r['id'] == 'r')['intervals']
    off = 100 + 50 * len(GOLDEN)             # write_golden_bam places the extra record after the golden ones
    middle = (off + 300, off + 447)
    assert not any(a < middle[1] and b > middle[0] for a, b, _s in tiles)
    assert sum(1 for t in tiles if t[2] > 0) == 2


def test_gated_ma_nuc_does_not_fall_back_to_legacy_calls(tmp_path):
    _p, r = _one(tmp_path, {'MA': _ma(1000, nuc_QQQ=[(100, 147)]), 'AQ': [20, 255, 255],
                            'ns': [100], 'nl': [147], 'nq': [20]})
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}])
    assert r.get_tag('MA') == '1000;nuc.QQQ:' and not r.has_tag('ns') and not r.has_tag('nq')


def test_short_aq_bytes_fail_a_gate_and_scalar_aq_does_not_crash(tmp_path):
    _p, r = _one(tmp_path, {'MA': _ma(1000, tf_QQQ=[(100, 20), (300, 20)]), 'AQ': [200, 255, 255]})
    _gated(r, [{'layer': 'tf', 'quality_name': 'tq', 'min_value': 100}])
    assert r.get_tag('MA') == '1000;tf.QQQ:101-20'          # the call without bytes fails, as in FiberBrowser
    _p, r = _one(tmp_path, {'MA': _ma(1000, nuc_QQQ=[(100, 147)]), 'AQ': 42}, name='s')
    _gated(r, [{'layer': 'tf', 'quality_name': 'tq', 'min_value': 100}])
    assert r.get_tag('MA') == _ma(1000, nuc_QQQ=[(100, 147)])


def test_files_sharing_a_header_but_not_a_fire_verdict_are_refused(tmp_path):
    fire = [('f', 0, '1000M', {'MA': _ma(1000, nuc_Q=[(0, 147)], msp_=[(400, 60)], fire_Q=[(400, 60)]),
                               'AQ': [200, 240]})]
    plain = [('p', 0, '1000M', {'MA': _ma(1000, nuc_Q=[(0, 147)], msp_=[(400, 60)]), 'AQ': [200]})]
    def write(path, records):
        with pysam.AlignmentFile(str(path), 'wb', header=HEADER) as out:
            for name, flag, cigar, tags in records:
                x = pysam.AlignedSegment(out.header)
                x.query_name, x.flag, x.reference_id, x.reference_start = name, flag, 0, 100
                x.mapping_quality, x.cigarstring, x.query_sequence = 60, cigar, 'ACGT' * 250
                x.set_tag('MA', tags['MA'])
                x.set_tag('AQ', array.array('B', tags['AQ']))
                out.write(x)
        pysam.index(str(path))
        return str(path)
    a, b = write(tmp_path / 'a.bam', fire), write(tmp_path / 'b.bam', plain)
    gate = record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [a, b])
    r = _records(b)['p']
    with pytest.raises(ValueError, match='identical headers'):
        gate.transform(r)
    gate.transform(r, b)                                  # with its file: decided per file


@pytest.mark.parametrize('gates', ['nq150', 'tq100', 'fire230'])
def test_live_browser_peak_tiles_under_quality_gates(tmp_path, gates):
    """The peaks module's per-read tiles (gaps included) equal FiberBrowser's reads after its quality filters."""
    import copy
    _browser()
    from services.compact_read_loader import build_compact_reads_from_bam
    from services.read_quality_filters import apply_quality_filters
    from fiberhmm.scan.peaks_reads import compact_rows
    path = write_golden_bam(tmp_path / 'q.bam', QUALITY_RECORDS)
    gate = record_gate({'quality': QUALITY_GATES[gates]}, [path])
    want = {}
    for r in build_compact_reads_from_bam(path, CONTIG, 0, 3000, spanning_only=False, include_layers=False,
                                          short_terminal_footprint_bp=90, hide_terminal_gaps=True,
                                          terminal_gap_threshold=500):
        r = apply_quality_filters(copy.deepcopy(r), QUALITY_GATES[gates])
        if r is not None:
            want[r['id']] = [list(iv[:3]) for iv in r['intervals']]
    with pysam.AlignmentFile(path) as bam:
        got = {r['id']: r['intervals'] for r in compact_rows(bam, CONTIG, 0, 3000, record_gate=gate)}
    declared = {'msponly'} if gates == 'fire230' else set()
    for name in {n for n, *_r in QUALITY_RECORDS}:
        if name in declared:
            continue
        assert got.get(name) == want.get(name), name


# ------------------------------------------------------------------ audit round 2
def test_scalar_edge_tags_and_missing_fire_bytes(tmp_path):
    _p, r = _one(tmp_path, {'ns': [100, 300], 'nl': [147, 147], 'nq': [20, 200], 'rq': 'x'})
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}])
    assert list(r.get_tag('ns')) == [300]
    # a fire.Q group without its byte reads 0 (FiberBrowser's layer parser), so its MSP scores 0
    rec = ('f', 0, '1000M', {'MA': '1000;nuc.:101-147;msp.:301-100;fire.Q:301-100'})
    path = write_golden_bam(tmp_path / 'f.bam', [rec])
    r = _records(path)['f']
    record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [path]).transform(r, path)
    assert r.get_tag('MA') == '1000;nuc.:101-147;msp.:;fire.Q:'


def test_footprint_nq_gate_needs_every_merged_call_scored(tmp_path):
    """FiberBrowser leaves footprint qualities unset unless every nuc call (merged strand sections) has its bytes."""
    _p, r = _one(tmp_path, {'MA': '1000;nuc+Q:101-147;nuc-Q:301-147', 'AQ': [20]})
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}])
    assert r.get_tag('MA') == '1000;nuc+Q:101-147;nuc-Q:301-147'
    _p, r = _one(tmp_path, {'MA': '1000;nuc+Q:101-147;nuc-Q:301-147', 'AQ': [20, 200]}, name='b')
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 100}])
    assert r.get_tag('MA') == '1000;nuc+Q:;nuc-Q:301-147'


def test_only_the_first_nq_gate_gates_footprints(tmp_path):
    _p, r = _one(tmp_path, {'MA': _ma(1000, nuc_Q=[(100, 147)]), 'AQ': [100]})
    _gated(r, [{'layer': 'nuc', 'quality_name': 'nq', 'min_value': 50},
               {'layer': '*', 'quality_name': 'nq', 'min_value': 200}])
    assert r.get_tag('MA') == _ma(1000, nuc_Q=[(100, 147)])


# ------------------------------------------------------------------ audit round 3
def test_min_fp_quality_drops_low_footprints_from_module_records(tmp_path):
    _p, r = _one(tmp_path, {'MA': _ma(1000, nuc_Q=[(100, 147), (300, 147), (500, 147)]), 'AQ': [20, 200, 200]})
    gate = record_gate({'min_fp_quality': 100, 'min_footprints': 2})
    assert gate.keeps(r) and gate.transforms
    gate.transform(r)
    assert r.get_tag('MA') == _ma(1000, nuc_Q=[(300, 147), (500, 147)])


def test_legacy_msp_layer_rules_outside_fire_files(tmp_path):
    path, r = _one(tmp_path, {'ns': [0], 'nl': [100], 'as': [100, 300], 'al': [50, 50], 'aq': [20, 200]})
    gate = record_gate({'quality': [{'layer': 'msp', 'quality_name': 'hq', 'min_value': 100}]}, [path])
    gate.transform(r, path)
    assert list(r.get_tag('as')) == [300] and list(r.get_tag('aq')) == [200]


def test_fire_scores_match_on_the_reference_and_only_whole_legacy_streams(tmp_path):
    # a 10 bp deletion inside the MSP: its fire element ends 11 bp later on the reference, so it does not match
    rec = ('d', 0, '400M10D600M', {'MA': '1000;nuc.Q:1-147;msp.:301-100;fire.Q:301-101', 'AQ': [200, 240]})
    path = write_golden_bam(tmp_path / 'd.bam', [rec])
    r = _records(path)['d']
    record_gate({'quality': [{'layer': 'fire', 'quality_name': 'aq', 'min_value': 230}]}, [path]).transform(r, path)
    assert r.get_tag('MA').startswith('1000;nuc.Q:1-147;msp.:;')


# ------------------------------------------------------------------ 3.3.1 golden: FiberHMM never filters by default
GOLDEN_331 = __import__('pathlib').Path(__file__).parent / 'data' / 'scan_default_golden_331.json'


def _same_value(got, want, path=''):
    """Equal JSON values, floats within 1e-9 relative and tab-separated table lines field by field (other
    numpy/scipy builds round in the last bits). Returns the first differing path, or None."""
    if isinstance(want, dict) and isinstance(got, dict):
        if set(got) != set(want):
            return f'{path}: keys {sorted(set(got) ^ set(want))}'
        for k in want:
            bad = _same_value(got[k], want[k], f'{path}/{k}')
            if bad:
                return bad
        return None
    if isinstance(want, list) and isinstance(got, list):
        if len(got) != len(want):
            return f'{path}: {len(got)} items, golden {len(want)}'
        for i, (g, w) in enumerate(zip(got, want)):
            bad = _same_value(g, w, f'{path}/{i}')
            if bad:
                return bad
        return None
    if isinstance(want, str) and isinstance(got, str):
        gf, wf = got.split('\t'), want.split('\t')
        ok = len(gf) == len(wf) and all(_same_field(a, b) for a, b in zip(gf, wf))
        return None if ok else f'{path}: {got[:200]!r} != {want[:200]!r}'
    if isinstance(want, float) or isinstance(got, float):
        try:
            return None if math.isclose(float(got), float(want), rel_tol=1e-9, abs_tol=1e-12) else f'{path}: {got} != {want}'
        except (TypeError, ValueError):
            return f'{path}: {got!r} != {want!r}'
    return None if got == want else f'{path}: {got!r} != {want!r}'


def _without_digests(value):
    """A manifest without the byte digests of its tables and calibration records and without the scan ID (which
    digests the calibration record): what other numpy builds may change in the last bit of a float."""
    if isinstance(value, dict):
        return {k: _without_digests(v) for k, v in value.items() if k not in ('sha256', 'digest', 'scan_id')}
    if isinstance(value, list):
        return [_without_digests(v) for v in value]
    return value


def _without_gap_seen(captured: dict) -> dict:
    """``captured`` (a golden capture) without the manifest units keys 3.3.2 records beside the plan
    (``units.max_terminal_gap_seen*``, not part of the scan's key), after checking they are there: every planned unit
    measured, with the policy's quality floor."""
    import copy
    out = copy.deepcopy(captured)
    manifests = []

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get('manifest'), dict) and isinstance(v['manifest'].get('units'), dict):
                manifests.append(v['manifest'])
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(out)
    assert manifests, 'no manifest in the capture'
    for m in manifests:
        units = m['units']
        seen = units.pop('max_terminal_gap_seen')
        assert isinstance(seen, dict) and seen and all(v is None or (isinstance(v, int) and v >= 0)
                                                       for v in seen.values())
        assert isinstance(units.pop('max_terminal_gap_seen_min_fp_quality'), int)
        units.pop('max_terminal_gap_seen_calibration', None)
    return out


def _located(value):
    """``value`` without what depends on where the checkout is: the nuc calibration record names its input files by
    absolute path, so its byte digest, and the scan ID that digests it (manifest, scan key, the annotated BAMs'
    @PG DS), differ between checkouts. The record's content (paths masked) is compared on its own."""
    import re
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == 'scan_id':
                out[k] = '<scan id>'
            elif k == 'calibration' and isinstance(v, dict) and 'digest' in v:
                out[k] = dict(_located(v), digest='<calibration digest>')
            else:
                out[k] = _located(v)
        return out
    if isinstance(value, list):
        return [_located(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r'scan_id=[0-9a-f]+', 'scan_id=<scan id>', value)
        return re.sub(r'"scan_id": ?"[0-9a-f]+"', '"scan_id":"<scan id>"', value)
    return value


@pytest.mark.parametrize('explicit', [False, True], ids=['no_policy', 'explicit_defaults'])
def test_defaults_equal_331(tmp_path, explicit):
    """FiberHMM never filters by default: with no read policy, or with every filter key given at its default, the
    scans (manifest, scan key, calibration records, tables, annotated BAMs) and the consensus loader match the
    committed golden (3.3.1 for Hia5, edge_ma, and consensus; DddA nuc-calibration entries updated for consistent
    m5c_mask handling)."""
    import sys
    sys.path.insert(0, str(GOLDEN_331.parent.parent))
    from golden331 import capture
    from fiberhmm.scan.read_filters import FILTER_DEFAULTS
    import numpy
    golden = json.loads(GOLDEN_331.read_text())
    got = capture(tmp_path / 'g', explicit_filters=dict(FILTER_DEFAULTS, min_mapq=0, duplicates='exclude',
                                                       chimeras='exclude') if explicit else None)
    # With the numpy and pysam builds the golden was written with, everything compares exactly (tables line for
    # line, calibration records, manifests, scan keys and IDs, the consensus digests); other builds round floats
    # differently in the last bits, so floats then compare within 1e-9 (6 significant digits for the consensus).
    exact = numpy.__version__ in golden['_env']['numpy'] and pysam.__version__ in golden['_env']['pysam']
    for name in ('fh321_ft13', 'fh300', 'locus_variant', 'edge', 'edge_ma', 'edge_repeat'):
        g, w = _located(_without_gap_seen(got[name])), _located(golden[name])
        if exact:
            assert g == w, name
            continue
        assert _same_value(g['tables'], w['tables'], name) is None
        assert _same_value(g['calibration'], w['calibration'], name) is None
        assert _same_value(_without_digests(g['scan_key']), _without_digests(w['scan_key']), name) is None
        assert g['scan_key']['base'] == w['scan_key']['base'], name
        assert g['scan_key']['read_policy'] == w['scan_key']['read_policy'] == w['manifest']['read_policy'], name
        assert g['manifest']['read_policy'] == w['manifest']['read_policy'], name
        assert _same_value(_without_digests(g['manifest']), _without_digests(w['manifest']), name) is None
        assert g['annotated'] == w['annotated'], name
        if g['calibration'] == w['calibration']:
            # the same calibration record: the same module blocks
            assert g['manifest']['modules'] == w['manifest']['modules'], name
    for name in ('consensus', 'consensus_edge'):
        for load, want in golden[name].items():
            have = dict(got[name][load])
            if 'sha256_exact' in want and not exact:
                have.pop('sha256_exact')            # other builds: floats compare to 6 significant digits
                want = {k: v for k, v in want.items() if k != 'sha256_exact'}
            assert have == want, (name, load)
