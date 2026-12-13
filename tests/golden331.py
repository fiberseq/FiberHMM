"""Capture of FiberHMM's default-policy outputs, for the 3.3.1 byte-identity golden (tests/data/scan_default_golden_331.json).

``capture(tmp)`` runs, with every read-policy key absent (FiberHMM never filters by default):

* ``fiberhmm-scan`` (annotation on) over the two real-tool fixtures and the DddA locus variant (per-call qualities
  and schema 5 signal tags, so a filter that leaked into the defaults would change it);
* the same over an edge-case input (``write_edge_bams``: duplicates, QC-fail, supplementary, legacy reverse
  soft-clipped, MA beside Ma, same-key twins, records repeated in a second file);
* the consensus BAM loader (``load_bam_payload``: plain, chosen read names, capped sampled load) and its sampling
  scan over the DddA locus and the edge input.

It records the scan IDs, the manifests and calibration records (the FiberHMM version and absolute paths masked:
they are provenance, not output), every table as lines, and every annotated BAM record. The golden was written by
this module at 3.3.1 (56eb567c); ``test_scan_read_filters.test_defaults_equal_331`` compares a fresh capture.
"""
from __future__ import annotations

import array
import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).parent
FIX = HERE / 'fixtures'
REAL = {'fh321_ft13': FIX / 'fire_contract' / 'fiberhmm3.2.1_call_ft0.13_fire.bam',
        'fh300': FIX / 'fibertools_frame' / 'fiberhmm3.0.0_call.bam'}


def _mask(value, roots, key=None):
    """Provenance replaced by stable tokens: the FiberHMM version, absolute paths, and the content IDs of files
    this run wrote (BAM bytes depend on the htslib build, not on FiberHMM)."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == 'fiberhmm' and isinstance(v, dict) and 'version' in v:
                v = dict(v, version='<version>')
            out[_mask(k, roots)] = _mask(v, roots, k)
        return out
    if isinstance(value, list):
        return [_mask(v, roots, key) for v in value]
    if isinstance(value, str):
        for token, root in roots:
            value = value.replace(root, token)
        return value
    return value


def _roots(tmp):
    import fiberhmm
    return [('<out>', str(Path(tmp).resolve())), ('<out>', str(tmp)), ('<fixtures>', str(FIX.resolve())),
            ('<package>', str(Path(fiberhmm.__file__).parent.resolve()))]


def _digest(value) -> str:
    """SHA-256 of a JSON value, floats written to 10 significant digits."""
    import hashlib

    def norm(x):
        if isinstance(x, float):
            return format(x, '.10g')
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        if isinstance(x, list):
            return [norm(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(norm(value), sort_keys=True, default=str).encode()).hexdigest()


def scan_dir(d: Path, roots, generated_input=False) -> dict:
    """``generated_input``: the input BAM was written by this run (its content ID, and so the scan ID, depend on
    the htslib build): those are masked too."""
    import pysam
    out = {}
    manifest = json.loads((d / 'manifest.json').read_text())
    roots = list(roots)
    for f in manifest.get('outputs', {}).get('annotated', []):
        roots.append(('<annotated content id>', f['content_id']))
    if generated_input:
        roots.append(('<scan id>', manifest['scan_id']))
        for ds in manifest['datasets']:
            for f in ds['files']:
                roots.append(('<input content id>', f['content_id']))
    out['scan_id'] = '<scan id>' if generated_input else manifest['scan_id']
    out['scan_key'] = _mask(json.loads((d / 'work' / 'scan_key.json').read_text()), roots)
    out['manifest'] = _mask(manifest, roots)
    out['calibration'] = {str(p.relative_to(d)): _mask(json.loads(p.read_text()), roots)
                          for p in sorted(d.glob('*/extra/calibration.json'))}
    out['tables'] = {str(p.relative_to(d)): gzip.decompress(p.read_bytes()).decode().splitlines()
                     for p in sorted(d.rglob('*.tsv.bgz')) if 'work' not in p.parts}
    bams = {}
    for p in sorted(d.rglob('*.bam')):
        if 'work' in p.parts:
            continue
        with pysam.AlignmentFile(str(p), check_sq=False) as bam:
            header = bam.header.to_dict()
            for pg in header.get('PG', []):
                if str(pg.get('ID', '')).startswith('fiberhmm-scan'):
                    pg['VN'] = '<version>'
                    pg.pop('CL', None)
            records = [r.to_string() for r in bam.fetch(until_eof=True)]
            bams[str(p.relative_to(d))] = dict(header=_mask(header, roots), n_records=len(records),
                                               records_sha256=_digest(records))
    out['annotated'] = bams
    return out


def _payload_summary(payload, roots):
    """The payload's structure (every non-float value) exactly, and its floats to 6 significant digits (other numpy
    builds differ in the last bits); ``sha256_exact`` is informational."""
    import hashlib
    clean = _mask({k: v for k, v in payload.items() if k != 'input_files'}, roots)
    clean = json.loads(json.dumps(clean, sort_keys=True, default=str))
    floats = []

    def structure(x):
        if isinstance(x, float):
            floats.append(format(x, '.6g'))
            return '<float>'
        if isinstance(x, dict):
            return {k: structure(v) for k, v in x.items()}
        if isinstance(x, list):
            return [structure(v) for v in x]
        return x
    shape = structure(clean)
    sha = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()  # noqa: E731
    return dict(strata=len(clean.get('strata', [])),
                units=sum(len(s.get('evidence_units', {}).get('units', s.get('units', [])) or [])
                          for s in clean.get('strata', [])),
                structure_sha256=sha(shape), floats_6g_sha256=sha(floats), sha256_exact=_digest(clean))


def write_edge_bams(locus, folder):
    """The DddA locus plus the records the read-policy keys and fixes of 3.3.2 touch, in two files of one dataset:
    the first holds a duplicate (0x400), a plain QC-fail record (0x200, no chimera mark), a soft-clipped
    supplementary and a reverse soft-clipped record with legacy ns/nl only (the file declares coord=molecular); the
    second a record sharing (QNAME, FLAG, contig, start) with one of the first but not its calls, and records
    repeated byte for byte. Also a third file: the locus with an unusable MA beside a valid Ma."""
    import pysam
    folder = Path(folder)
    with pysam.AlignmentFile(str(locus)) as bam:
        header = bam.header.to_dict()
        recs = list(bam.fetch(until_eof=True))
    out1, out2 = folder / 'edge1.bam', folder / 'edge2.bam'
    h = pysam.AlignmentHeader.from_dict(header)

    def clone(r, name=None, flag=None):
        a = pysam.AlignedSegment.fromstring(r.to_string(), h)
        if name is not None:
            a.query_name = name
        if flag is not None:
            a.flag = flag
        return a
    extra = []
    extra.append(clone(recs[0], 'm9/9001/ccs', 0x400))
    extra.append(clone(recs[1], 'm9/9002/ccs', 0x200))
    supp = clone(recs[2], flag=0x800)
    n = supp.query_length
    seq = supp.query_sequence
    supp.cigarstring = f'300S{n - 300}M'
    supp.query_sequence = seq
    supp.reference_start += 300
    supp.set_tag('MA', recs[2].get_tag('MA'))
    supp.set_tag('st', 'CT')
    extra.append(supp)
    rev = clone(recs[3], 'm9/9003/ccs', 16)
    nuc = next(p for p in rev.get_tag('MA').split(';')[1:] if p.startswith('nuc'))
    starts, lens = zip(*[(int(t.split('-')[0]) - 1, int(t.split('-')[1])) for t in nuc.split(':', 1)[1].split(',')])
    seq = rev.query_sequence
    rev.cigarstring = f'200S{len(seq) - 200}M'
    rev.query_sequence = seq
    rev.reference_start += 200
    rev.set_tag('MA', None)
    rev.set_tag('ns', array.array('I', starts))
    rev.set_tag('nl', array.array('I', lens))
    rev.set_tag('st', 'CT')
    extra.append(rev)
    bad = clone(recs[4], 'm9/9004/ccs')
    bad.set_tag('Ma', recs[4].get_tag('MA'))
    bad.set_tag('MA', 'invalid')
    twin = clone(recs[5])
    twin.set_tag('MA', ';'.join(p for p in recs[5].get_tag('MA').split(';') if not p.startswith('tf')))
    with pysam.AlignmentFile(str(out1), 'wb', header=h) as f:
        for r in sorted(recs + extra, key=lambda r: (r.reference_start, r.query_name)):
            f.write(r)
    # Repeated molecules (fp and nfr refuse a dataset that holds one twice): a same-key twin, and records repeated
    # byte for byte, in a second file
    with pysam.AlignmentFile(str(out2), 'wb', header=h) as f:
        for r in sorted([twin] + [clone(r) for r in recs[6:9]], key=lambda r: r.reference_start):
            f.write(r)
    # An unusable MA beside a valid Ma: in its own file, which only peaks reads (nuc's decoder refuses such an MA)
    out3 = folder / 'edge_ma.bam'
    with pysam.AlignmentFile(str(out3), 'wb', header=h) as f:
        for r in sorted(recs + [bad], key=lambda r: (r.reference_start, r.query_name)):
            f.write(r)
    for o in (out1, out2, out3):
        pysam.index(str(o))
    return [str(out1), str(out2)], str(out3)


def _consensus(paths, roots):
    from fiberhmm.inference.consensus.bam import load_bam_payload
    from fiberhmm.inference.consensus.loader_sampling import scan as sampling_scan
    from fiberhmm.inference.consensus.parameters import parse_options
    region = dict(chrom='chr1', start=500, end=5000)
    ds = [dict(dataset_id='x', paths=list(paths))]
    out = dict(plain=_payload_summary(load_bam_payload(ds, region), roots))
    names = {'x': ['m9/2001/ccs', 'm9/2007/ccs', 'm9/9001/ccs', 'm9/9002/ccs', 'm9/9004/ccs']}
    out['read_names'] = _payload_summary(load_bam_payload(ds, region, read_names=names), roots)
    capped = parse_options({'cr': {'engine': 'lattice_recaller'},
                            'recaller': {'max_discovery_molecules': 8, 'max_quantification_molecules': 8}})
    out['sampled'] = _payload_summary(load_bam_payload(ds, region, capped), roots)
    seen, rows = sampling_scan(list(paths), region, 0)
    out['sampling'] = dict(seen=seen, rows=[list(r) for r in rows])
    return out


def capture(tmp, *, explicit_filters=None) -> dict:
    """Default-policy outputs. ``explicit_filters``: a filters mapping given explicitly (its keys at their
    defaults), which must give the same capture as no policy at all."""
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.cli import main
    from fiberhmm.scan.testing import write_daf_locus_bam
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    # The nuc calibration records the installed distribution's version (provenance), and the scan ID digests the
    # calibration record: pin it, so the capture does not depend on which FiberHMM is installed.
    import fiberhmm.nuc.calibration as nuc_calibration
    pinned, nuc_calibration._version = nuc_calibration._version, lambda: '<version>'
    try:
        return _capture(tmp, explicit_filters)
    finally:
        nuc_calibration._version = pinned


def _capture(tmp, explicit_filters):
    from fiberhmm.scan import plan, run_units
    from fiberhmm.scan.cli import main
    from fiberhmm.scan.testing import write_daf_locus_bam
    roots = _roots(tmp)
    result = {}
    params = None
    if explicit_filters is not None:
        params = tmp / 'p.json'
        params.write_text(json.dumps({'read_policy': {'filters': explicit_filters}}))
    for name, bam in REAL.items():
        d = tmp / name
        with redirect_stdout(io.StringIO()):
            assert main(['--bam', str(bam), '--genome', '--modules', 'fp,nfr,peaks,nuc', '--chemistry', 'hia5-pacbio',
                         '--cores', '2', '-o', str(d)] + (['--parameters', str(params)] if params else [])) == 0
        result[name] = scan_dir(d, roots)
    # The DddA locus with per-call qualities and signal tags (tests/test_scan_read_filters._locus_variant).
    import sys
    sys.path.insert(0, str(HERE))
    from test_scan_read_filters import _locus_variant
    locus = write_daf_locus_bam(tmp / 'locus.bam')
    variant = _locus_variant(locus, tmp / 'variant.bam')
    units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
    d = tmp / 'locus_scan'
    # (fp, peaks and nuc: nfr's variant spreads on this small locus differ between numpy builds by more than
    # rounding; the real-tool fixtures above cover nfr)
    run_units([{'dataset_id': 'x', 'paths': [variant]}], units, modules=['fp', 'peaks', 'nuc'], out=d, annotate=True,
              read_policy={'filters': dict(explicit_filters)} if explicit_filters is not None else None, cores=1)
    result['locus_variant'] = scan_dir(d, roots, generated_input=True)
    # The edge records (duplicates, QC-fail, supplementary, legacy reverse soft-clipped, MA/Ma, same-key twins,
    # records repeated in a second file) through the scan and the consensus loaders.
    edge, edge_ma = write_edge_bams(locus, tmp)
    d = tmp / 'edge_ma_scan'
    run_units([{'dataset_id': 'x', 'paths': [edge_ma]}], units, modules=['peaks'], out=d, annotate=True,
              read_policy={'filters': dict(explicit_filters)} if explicit_filters is not None else None, cores=1)
    result['edge_ma'] = scan_dir(d, roots, generated_input=True)
    policy = {'filters': dict(explicit_filters)} if explicit_filters is not None else None
    d = tmp / 'edge_scan'
    run_units([{'dataset_id': 'x', 'paths': edge[:1]}], units, modules=['fp', 'peaks', 'nuc'], out=d, annotate=True,
              read_policy=policy, cores=1)
    result['edge'] = scan_dir(d, roots, generated_input=True)
    d = tmp / 'edge_repeat_scan'
    run_units([{'dataset_id': 'x', 'paths': edge}], units, modules=['peaks', 'nuc'], out=d, annotate=True,
              read_policy=policy, cores=1)
    result['edge_repeat'] = scan_dir(d, roots, generated_input=True)
    # The consensus loaders, no record gate (the default).
    result['consensus'] = _consensus([variant], roots)
    result['consensus_edge'] = _consensus(edge, roots)
    return result


#: Read-policy keys FiberHMM had before 3.3.1's filters (scan admission): alone or together they keep 3.3.1's scan
#: IDs and outputs in 3.3.2. Each policy below changes which edge records a scan reads.
LEGACY_KEY_POLICIES = {
    'min_mapq': {'min_mapq': 20},
    'duplicates': {'duplicates': 'include'},
    'secondary': {'secondary': 'include'},
    'supplementary': {'supplementary': 'exclude'},
    'chimeras': {'chimeras': 'include'},
    'all': {'min_mapq': 20, 'duplicates': 'include', 'secondary': 'include', 'supplementary': 'exclude'},
}


def write_legacy_key_bam(locus, folder):
    """The first edge file (duplicate, QC-fail, soft-clipped supplementary, reverse legacy record) plus a MAPQ-5
    record and a secondary record: one record for each pre-3.3.1 key to admit or drop."""
    import pysam
    folder = Path(folder)
    edge, _edge_ma = write_edge_bams(locus, folder)
    with pysam.AlignmentFile(edge[0]) as bam:
        h = bam.header
        recs = list(bam.fetch(until_eof=True))
    plain = [r for r in recs if not (r.is_duplicate or r.is_qcfail or r.is_supplementary or r.is_reverse)]
    low = pysam.AlignedSegment.fromstring(plain[6].to_string(), h)
    low.query_name, low.mapping_quality = 'm9/9101/ccs', 5
    sec = pysam.AlignedSegment.fromstring(plain[7].to_string(), h)
    sec.query_name, sec.flag = 'm9/9102/ccs', 0x100
    out = folder / 'legacy_keys.bam'
    with pysam.AlignmentFile(str(out), 'wb', header=h) as f:
        for r in sorted(recs + [low, sec], key=lambda r: (r.reference_start, r.query_name)):
            f.write(r)
    pysam.index(str(out))
    return str(out)


def capture_legacy_keys(tmp) -> dict:
    """Scans (fp, peaks, nuc, annotation on) of the legacy-key edge input under each of ``LEGACY_KEY_POLICIES``,
    and a ``fiberhmm-scan`` CLI run of a real-tool fixture under all of them together."""
    import fiberhmm.nuc.calibration as nuc_calibration
    pinned, nuc_calibration._version = nuc_calibration._version, lambda: '<version>'
    try:
        from fiberhmm.scan import plan, run_units
        from fiberhmm.scan.cli import main
        from fiberhmm.scan.testing import write_daf_locus_bam
        tmp = Path(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        roots = _roots(tmp)
        locus = write_daf_locus_bam(tmp / 'locus.bam')
        bam = write_legacy_key_bam(locus, tmp)
        units = plan({'chr1': 6000}, genome=True, unit_bp=2000, stride_bp=2000)
        result = {}
        for name, filters in LEGACY_KEY_POLICIES.items():
            d = tmp / f'scan_{name}'
            run_units([{'dataset_id': 'x', 'paths': [bam]}], units, modules=['fp', 'peaks', 'nuc'], out=d,
                      annotate=True, read_policy={'filters': dict(filters)}, cores=1)
            result[name] = scan_dir(d, roots, generated_input=True)
        params = tmp / 'p.json'
        params.write_text(json.dumps({'read_policy': {'filters': LEGACY_KEY_POLICIES['all']}}))
        d = tmp / 'cli_all'
        with redirect_stdout(io.StringIO()):
            assert main(['--bam', str(REAL['fh321_ft13']), '--genome', '--modules', 'fp,nfr,peaks,nuc',
                         '--chemistry', 'hia5-pacbio', '--cores', '2', '-o', str(d), '--parameters', str(params)]) == 0
        result['cli_all'] = scan_dir(d, roots)
        return result
    finally:
        nuc_calibration._version = pinned


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'legacy-keys':
        import tempfile
        target = HERE / 'data' / 'scan_legacy_keys_golden_331.json'
        with tempfile.TemporaryDirectory() as t:
            got = capture_legacy_keys(Path(t) / 'g')
        import numpy
        import pysam
        got['_about'] = ('FiberHMM 3.3.1 (56eb567c) outputs under the pre-3.3.1 read-policy keys alone (min_mapq, '
                         'duplicates, secondary, supplementary, chimeras) from tests/golden331.capture_legacy_keys. '
                         'Versions and absolute paths masked.')
        got['_env'] = dict(numpy=numpy.__version__, pysam=pysam.__version__)
        target.write_text(json.dumps(got, sort_keys=True, indent=0))
        sys.exit(0)
    import sys
    import tempfile
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'data' / 'scan_default_golden_331.json'
    with tempfile.TemporaryDirectory() as t:
        got = capture(Path(t) / 'g')
    got['_about'] = ('FiberHMM 3.3.1 (56eb567c) default-policy outputs from tests/golden331.py: fiberhmm-scan with '
                     'annotation (real-tool fixtures, DddA locus variant) and the consensus BAM loader. Versions and '
                     'absolute paths masked. Tables compared field by field (floats within 1e-9 relative).')
    target.write_text(json.dumps(got, sort_keys=True, indent=0))
