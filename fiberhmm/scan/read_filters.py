"""FiberBrowser's read-track filters on BAM records, for the scan read policy (FiberHMM 3.3.1).

FiberBrowser shows a read only when it passes its read filters; a scan made from the browser must read the
same records. The scan read policy's ``filters`` carry them (``fiberhmm.scan.reads.DEFAULT_READ_POLICY``):

* ``min_footprints`` / ``uncalled`` / ``min_fp_quality``: the Min footprints rule
  (FiberBrowser ``bam_tags.record_passes_call_rule`` and ``record_footprint_count``);
* ``signal``: the signal predicates (``signal_evidence.record_keeps_signal``);
* ``quality``: the layer quality gates (``read_quality_filters.apply_quality_filters``), which drop
  intervals from a record's MA layers before any module reads them;
* ``qcfail`` (3.3.2, opt-in): ``'exclude'`` drops plain QC-fail records (FLAG 0x200 without a chimera mark), which
  the read track hides (``bam_tags.record_passes_read_policy``); marked chimeras follow the ``chimeras`` key;
* ``consensus_duplicates`` (3.3.2, opt-in): ``'exclude'`` drops duplicate records (FLAG 0x400) in the consensus
  loaders too (fp and nfr's evidence, ``load_bam_payload``, the sampling scan), which admit them by default; the
  other readers follow the ``duplicates`` key, which excludes them by default.
* ``consensus_nonspanning`` (3.3.2, opt-in): ``'exclude'`` keeps only records covering the whole region a consensus
  load reads (FiberBrowser's Spanning reads only, as its Find classes cohort reads it), in the consensus loaders only.

Every key is absent at its default, so a default read policy, its scan key and its manifest are 3.3.1's.

This module is a port: names and rules follow FiberBrowser's. It never imports FiberBrowser.
"""
from __future__ import annotations

import functools

import array
import copy
import hashlib
import json
import math
import re
import struct
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# ------------------------------------------------------------------ policy keys
FILTER_DEFAULTS = {'min_footprints': 0, 'uncalled': 'include', 'min_fp_quality': 0, 'signal': {}, 'quality': [],
                   'qcfail': 'include', 'consensus_duplicates': 'include', 'consensus_nonspanning': 'include',
                   'max_terminal_gap': None}
#: Keys that act in the consensus loaders only (``keeps_evidence``): alone they leave every other reader as it is.
CONSENSUS_ONLY = ('consensus_duplicates', 'consensus_nonspanning')
SIGNAL_KEYS = ('hideBackground', 'excludeUnscored', 'requireDetectable', 'requireStructure')


def normalize_filters(filters: Mapping) -> dict:
    """Validate the 3.3.1 filter keys of ``filters`` in place and return their canonical values.

    Canonical forms make equal filters hash equally: ``signal`` keeps only its true predicates (sorted),
    ``quality`` only gates with ``min_value > 0`` (FiberBrowser applies no others), sorted."""
    out = {}
    mf = filters.get('min_footprints', 0)
    if isinstance(mf, bool) or not isinstance(mf, (int, float)) or int(mf) != mf:
        raise ValueError('read_policy.filters.min_footprints must be an integer')
    if int(mf) < 0:
        raise ValueError('read_policy.filters.min_footprints must be >= 0')
    out['min_footprints'] = int(mf)
    q = filters.get('min_fp_quality', 0)
    if isinstance(q, bool) or not isinstance(q, (int, float)) or int(q) != q or not 0 <= int(q) <= 255:
        raise ValueError('read_policy.filters.min_fp_quality must be an integer from 0 to 255')
    out['min_fp_quality'] = int(q)
    uncalled = filters.get('uncalled', 'include')
    if uncalled not in ('include', 'exclude'):
        raise ValueError("read_policy.filters.uncalled must be one of ('include', 'exclude')")
    out['uncalled'] = uncalled
    gap = filters.get('max_terminal_gap')
    if gap is not None:
        if isinstance(gap, bool) or not isinstance(gap, (int, float)) or int(gap) != gap or int(gap) < 0:
            raise ValueError('read_policy.filters.max_terminal_gap must be null or an integer >= 0')
        gap = int(gap) or None          # 0: off, as FiberBrowser's Max gap 0 (Hide terminal gaps off)
    out['max_terminal_gap'] = gap
    for key in ('qcfail', 'consensus_duplicates', 'consensus_nonspanning'):
        value = filters.get(key, 'include')
        if value not in ('include', 'exclude'):
            raise ValueError(f"read_policy.filters.{key} must be one of ('include', 'exclude')")
        out[key] = value
    signal = filters.get('signal', {})
    if signal is None:
        signal = {}
    if not isinstance(signal, Mapping) or set(signal) - set(SIGNAL_KEYS) \
            or any(type(v) is not bool for v in signal.values()):
        raise ValueError(f'read_policy.filters.signal must map {", ".join(SIGNAL_KEYS)} to booleans')
    out['signal'] = {k: True for k in SIGNAL_KEYS if signal.get(k) is True}
    quality = filters.get('quality', [])
    if quality is None:
        quality = []
    if not isinstance(quality, (list, tuple)):
        raise ValueError('read_policy.filters.quality must be a list of {layer, quality_name, min_value}')
    gates = []
    for g in quality:
        if not isinstance(g, Mapping) or set(g) - {'layer', 'quality_name', 'min_value'}:
            raise ValueError('read_policy.filters.quality entries are {layer, quality_name, min_value}')
        layer = g.get('layer')
        if layer is None or layer == '':
            layer = '*'          # absent, null or empty: every layer (FiberBrowser sends ``layer or '*'``)
        name = g.get('quality_name')
        value = g.get('min_value', 0)
        if not isinstance(layer, str) or not isinstance(name, str) or not name:
            raise ValueError('read_policy.filters.quality: layer and quality_name must be strings')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('read_policy.filters.quality: min_value must be a finite number')
        if value > 0:
            value = int(value) if float(value).is_integer() else float(value)
            gates.append({'layer': layer, 'quality_name': name, 'min_value': value})
    out['quality'] = [dict(t) for t in dict.fromkeys(tuple(sorted(g.items())) for g in gates)]
    return out


def is_default(key: str, value) -> bool:
    return value == FILTER_DEFAULTS[key]


# ------------------------------------------------------------------ MA helpers (FiberBrowser bam_tags)
_MA_INT = r"\d+(?:_\d+)*"
_MA_BODY_RE = re.compile(rf"(?:\s*\+?{_MA_INT}\s*-\s*[+-]?{_MA_INT}\s*)?(?:,(?:\s*\+?{_MA_INT}\s*-\s*[+-]?{_MA_INT}\s*)?)*")
_CALL_GROUPS = ('nuc', 'msp', 'tf')
_MA_FOOTPRINT_TYPES = ('nuc', 'tf', 'fp_v2')


def _strand_index(head: str) -> int:
    return next((i for i, c in enumerate(head) if c in '+-.'), -1)


def ma_tag_is_spec(ma) -> bool:
    """Whether an MA/Ma value parses as FiberHMM's ``parse_ma_tag`` parses it (FiberBrowser ``ma_tag_is_spec``)."""
    return _ma_tag_is_spec(str(ma))


@functools.lru_cache(maxsize=2048)
def _ma_tag_is_spec(ma: str) -> bool:
    pieces = ma.split(';')
    try:
        int(pieces[0])
    except ValueError:
        return False
    for section in pieces[1:]:
        if not section:
            continue
        head, colon, body = section.partition(':')
        if not colon or _strand_index(head) < 0 or not _MA_BODY_RE.fullmatch(body):
            return False
    return True


@functools.lru_cache(maxsize=2048)
def _ma_has_call_group(ma: str) -> bool:
    if not ma_tag_is_spec(ma):
        return False
    for section in ma.split(';')[1:]:
        head, _c, body = section.partition(':')
        if head[:_strand_index(head)] in _CALL_GROUPS and body.strip(','):
            return True
    return False


def _array_pair(read, start_tag, length_tag):
    """FiberBrowser ``interval_tag_pair``: both tags present and both arrays, else (None, None)."""
    from fiberhmm.io.legacy_tags import browser_interval_pair
    return browser_interval_pair(read, start_tag, length_tag)


def record_has_calls(read) -> bool:
    """FiberBrowser ``read_has_footprint_calls``: a non-empty MA/Ma nuc/msp/tf group of a spec MA, or a
    non-empty ns/nl or as/al array pair."""
    if not callable(getattr(read, 'has_tag', None)):
        return True
    for tag in ('MA', 'Ma'):
        try:
            if read.has_tag(tag) and _ma_has_call_group(str(read.get_tag(tag))):
                return True
        except (KeyError, ValueError, TypeError):
            continue
    for s, l in (('ns', 'nl'), ('as', 'al')):
        try:
            starts, _l = _array_pair(read, s, l)
            if starts is not None and len(starts):
                return True
        except (ValueError, TypeError):
            continue
    return False


def ma_footprint_count(ma) -> int:
    """FiberBrowser ``compact_read_loader.ma_footprint_count``: nuc, tf and fp_v2 intervals of a spec MA."""
    if not ma_tag_is_spec(str(ma or '')):
        return 0
    count = 0
    for part in str(ma or '').split(';')[1:]:
        head, sep, body = part.partition(':')
        name = re.split(r'[+\-.]', head, maxsplit=1)[0]
        if sep and name in _MA_FOOTPRINT_TYPES:
            count += sum(1 for iv in body.split(',') if '-' in iv)
    return count


def _read_ma_tags(read, group_frame):
    """(MA, AQ, AN, frame): FiberHMM's MA unless it is rejected beside an Ma, else fibertools' Ma (molecular)."""
    if read.has_tag('MA') and (not read.has_tag('Ma') or ma_tag_is_spec(str(read.get_tag('MA')))):
        return (read.get_tag('MA'), read.get_tag('AQ') if read.has_tag('AQ') else None,
                read.get_tag('AN') if read.has_tag('AN') else None, group_frame)
    if read.has_tag('Ma'):
        return (read.get_tag('Ma'), read.get_tag('Aq') if read.has_tag('Aq') else None,
                read.get_tag('An') if read.has_tag('An') else None, 'all')
    return None


def _ma_tokens(body: str):
    """FiberBrowser ``_ma_intervals``: [(q_start, q_end, length)] of the valid tokens."""
    parsed = []
    for token in body.split(','):
        token = token.strip()
        if not token or '-' not in token:
            continue
        try:
            start, length = map(int, token.split('-', 1))
        except ValueError:
            continue
        parsed.append((start - 1, start - 1 + length, length))
    return parsed


def ma_call_arrays(ma_tags, *, read_length: int, is_reverse: bool) -> Dict[str, tuple]:
    """FiberBrowser ``bam_tags.ma_call_arrays``: ``{'nuc': (starts, lengths, nq), 'msp': (starts, lengths, aq)}``
    in the SEQ frame, sorted by start ({} without a call group)."""
    if ma_tags is None:
        return {}
    ma_str = ma_tags[0]
    if not ma_str or not isinstance(ma_str, str) or not _ma_has_call_group(ma_str):
        return {}
    frame = ma_tags[3]
    try:
        aq = _byte_list(ma_tags[1])
    except TypeError:
        aq = []
    cursor = 0
    spec_by_name: Dict[str, str] = {}
    out: Dict[str, list] = {}
    for part in ma_str.split(';')[1:]:
        if ':' not in part:
            continue
        type_sig, body = part.split(':', 1)
        si = _strand_index(type_sig)
        if si < 0:
            continue
        name, qualspec = type_sig[:si], type_sig[si + 1:]
        n_qual = len(qualspec)
        if not name or spec_by_name.setdefault(name, qualspec) != qualspec:
            cursor += n_qual * sum(1 for t in body.split(',') if t.strip() and '-' in t)
            continue
        parsed = _ma_tokens(body)
        base, cursor = cursor, cursor + n_qual * len(parsed)
        if name not in ('nuc', 'msp'):
            continue
        molecular = frame == 'all' or frame.is_molecular(name, type_sig[si])
        flip = bool(molecular and is_reverse and read_length)
        rows = []
        for k, (q_start, q_end, length) in enumerate(parsed):
            if flip:
                q_start, q_end = read_length - q_end, read_length - q_start
            off = base + k * n_qual
            quals = aq[off:off + n_qual] if n_qual and off + n_qual <= len(aq) else None
            rows.append((q_start, length, quals))
        out[name] = sorted(out.get(name, []) + rows, key=lambda r: r[0])
    result = {}
    for name, rows in out.items():
        have = bool(rows) and all(r[2] is not None for r in rows)
        result[name] = ([r[0] for r in rows], [r[1] for r in rows], [int(r[2][0]) for r in rows] if have else None)
    return result


_MA_DOT_FOOTPRINT_RE = re.compile(r";(?:nuc|msp|tf)\.[A-Za-z]*:")


def _legacy_molecular_per_read(read) -> bool:
    """FiberBrowser ``read_legacy_tags_are_molecular(read, (False, True))``: the record-path default."""
    try:
        return read.has_tag('MA') and _MA_DOT_FOOTPRINT_RE.search(str(read.get_tag('MA'))) is not None
    except (AttributeError, KeyError):
        return False


def _ints(values):
    if values is None or isinstance(values, (str, bytes, int, float)):
        return None
    return [int(v) for v in values]


def _mapped_count(read, starts, lengths, seq_frame: bool, legacy=None) -> int:
    """FiberBrowser ``_mapped_legacy_count``: the footprints the read loader places on the reference.

    ``legacy``: the file's legacy frame (``peaks_reads.legacy_frame`` of its header), which the read track uses to
    place legacy calls; None keeps the per-record rule (an MA ``nuc.``/``msp.``/``tf.`` section marks the record's
    legacy tags molecular), which is the file rule's fallback when a header declares no frame."""
    from fiberhmm.scan.peaks_reads import CigarCoordMapper, map_tagged_footprints
    starts, lengths = _ints(starts), _ints(lengths)
    if starts is None or lengths is None or len(starts) != len(lengths):
        return 0
    if not starts:
        return 0
    read_length = read.query_length or 0
    if legacy is not None:
        from fiberhmm.scan.peaks_reads import read_legacy_is_molecular
        molecular = not seq_frame and read_legacy_is_molecular(read, legacy)
    else:
        molecular = not seq_frame and _legacy_molecular_per_read(read)
    if molecular and read.is_reverse and read_length > 0:
        starts = [read_length - (s + l) for s, l in zip(starts, lengths)]
    cigar = read.cigartuples
    if cigar:
        stats = read.get_cigar_stats()[1]
        aligned_blocks = int(stats[0] + stats[7] + stats[8])
        head = next((op for op, _n in cigar if op not in (4, 5)), None)
        tail = next((op for op, _n in reversed(cigar) if op not in (4, 5)), None)
        fast = not (aligned_blocks == 0 or head not in (0, 7, 8) or tail not in (0, 7, 8)
                    or (aligned_blocks == 1 and stats[1]) or any(n == 0 for _op, n in cigar))
        if fast:
            first, last = read.query_alignment_start, read.query_alignment_end
            leading_clip = first > 0
            count = 0
            for start, length in zip(starts, lengths):
                end = start + length - 1
                if first <= start < last:
                    count += 1
                elif aligned_blocks == 1:
                    count += end >= start and start < last and end >= first
                elif start < first:
                    count += (end >= start and end >= first) if leading_clip else 1
            return count
    mapper = CigarCoordMapper(cigar or (), read.reference_start)
    return len(map_tagged_footprints(starts, lengths, None, mapper, min_fp_quality=0))


def _msp_complement(starts, lengths, read_length):
    from fiberhmm.scan.peaks_reads import msp_complement
    return msp_complement(starts, lengths, read_length)


def footprint_call_count(read, group_frame, legacy=None) -> int:
    """FiberBrowser ``footprint_call_count``: MA nuc calls that place on the reference, else ns/nl, else the
    stretches between MA msp (else as/al) calls, else the MA/Ma footprint annotations (a TF-only record)."""
    try:
        arrays = ma_call_arrays(_read_ma_tags(read, group_frame), read_length=read.query_length or 0,
                                is_reverse=bool(read.is_reverse))
        read_length = read.query_length or 0
        if 'nuc' in arrays:
            return _mapped_count(read, arrays['nuc'][0], arrays['nuc'][1], True)
        starts, lengths = _array_pair(read, 'ns', 'nl')
        if starts is not None:
            return _mapped_count(read, starts, lengths, False, legacy)
        if 'msp' in arrays:
            cs, cl = _msp_complement(arrays['msp'][0], arrays['msp'][1], read_length)
            return _mapped_count(read, cs, cl, True)
        ms, ml = _array_pair(read, 'as', 'al')
        if ms is not None:
            cs, cl = _msp_complement(ms, ml, read_length)
            return _mapped_count(read, cs, cl, False, legacy)
        for tag in ('MA', 'Ma'):
            if read.has_tag(tag) and (tag == 'Ma' or not read.has_tag('Ma') or ma_tag_is_spec(str(read.get_tag(tag)))):
                return ma_footprint_count(read.get_tag(tag))
    except (KeyError, ValueError, TypeError, AttributeError):
        pass
    return 0


def record_footprint_count(read, group_frame, min_fp_quality: int = 0, legacy=None) -> int:
    """FiberBrowser ``record_footprint_count``: the whole-record count; with ``min_fp_quality`` only MA nuc
    (first AQ byte, nq) or legacy nq calls of at least that quality count (calls without a quality count)."""
    if int(min_fp_quality or 0) <= 0:
        return footprint_call_count(read, group_frame, legacy)
    q = int(min_fp_quality)

    def kept(starts, lengths, quals):
        # As the loader (map_tagged_footprints): a call is dropped when its own quality byte is below the floor; a
        # call without one (a truncated quality array) stays (FiberBrowser, audit 63 B-H4).
        if quals is None:
            return list(starts), list(lengths)
        quals = list(quals)
        pairs = [(a, b) for i, (a, b) in enumerate(zip(starts, lengths)) if i >= len(quals) or int(quals[i]) >= q]
        return [a for a, _ in pairs], [b for _, b in pairs]
    try:
        arrays = ma_call_arrays(_read_ma_tags(read, group_frame), read_length=read.query_length or 0,
                                is_reverse=bool(read.is_reverse))
        if 'nuc' in arrays:
            s, l = kept(*arrays['nuc'])
            return _mapped_count(read, s, l, True)
        starts, lengths = _array_pair(read, 'ns', 'nl')
        if starts is not None:
            from fiberhmm.scan.peaks_reads import _optional_ints
            nq = _optional_ints(read.get_tag('nq')) if read.has_tag('nq') else None   # an array (as peaks reads it)
            s, l = kept(list(starts), list(lengths), nq)
            return _mapped_count(read, s, l, False, legacy)
    except (KeyError, ValueError, TypeError, AttributeError):
        return 0
    return footprint_call_count(read, group_frame, legacy)


def passes_call_rule(read, group_frame, *, uncalled: str, min_footprints: int, min_fp_quality: int,
                     legacy=None) -> bool:
    """FiberBrowser ``record_passes_call_rule`` (``hide_uncalled`` = ``uncalled == 'exclude'``), plus
    ``min_fp_quality`` at any threshold: a called record none of whose quality-scored footprints reaches it is
    dropped, as the read track draws no footprint of it. QC-fail and supplementary records are exempt."""
    hide = uncalled == 'exclude'
    threshold = int(min_footprints)
    q = int(min_fp_quality)
    if not hide and threshold <= 0 and q <= 0:
        return True
    if read.is_qcfail or read.is_supplementary:
        return True
    if not hide and threshold <= 0:
        # min_fp_quality only
        if not record_has_calls(read):
            return True
        return not (record_footprint_count(read, group_frame, q, legacy) == 0
                    and footprint_call_count(read, group_frame, legacy) > 0)
    if not record_has_calls(read):
        return not hide and threshold <= 0
    if threshold <= 0:
        if q > 0:
            return not (record_footprint_count(read, group_frame, q, legacy) == 0
                        and footprint_call_count(read, group_frame, legacy) > 0)
        return True
    return record_footprint_count(read, group_frame, q, legacy) >= threshold


# ------------------------------------------------------------------ signal (FiberBrowser signal_evidence)
STATUS_CODES = {1: 'background', 0: 'detectable', -1: 'unclassified', -2: 'unscored'}
_CLASSES = {
    'no detectable DddB signal (consistent with untreated/failed)': 'background',
    'converted normally': 'detectable',
    'low but genuine DddB signal (consistent with quiet chromatin)': 'detectable',
    'unclassified': 'unclassified',
}
_ABSENT = object()


def _object(value):
    try:
        def reject_constant(v):
            raise ValueError(f'Invalid JSON number: {v}')
        result = json.loads(value, parse_constant=reject_constant) if isinstance(value, str) else value
        return result if isinstance(result, dict) else None
    except (ValueError, TypeError):
        return None


def signal_header(header) -> dict:
    """FiberBrowser ``signal_header``: the FIBERHMM-SIGNAL provenance (schema 5, or DDDB schema 4), else {}."""
    header = header.to_dict() if hasattr(header, 'to_dict') else header
    header = header if isinstance(header, dict) else {}
    comments = header.get('CO', [])
    for comment in reversed(comments if isinstance(comments, list) else []):
        for prefix, schema in (('FIBERHMM-SIGNAL:v1:', 5), ('FIBERHMM-DDDB-SIGNAL:v1:', 4)):
            if not isinstance(comment, str) or not comment.startswith(prefix):
                continue
            detail = _object(comment[len(prefix):])
            if not detail or detail.get('tag_schema') != schema:
                return {}
            codes = detail.get('codes')
            if codes is not None and codes != {v: k for k, v in STATUS_CODES.items()}:
                return {}
            return detail
    return {}


def _number(value):
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def signal_status(bg=_ABSENT, me=_ABSENT, db=_ABSENT, *, header=None) -> Tuple[str, str]:
    """(status, structure status) of FiberBrowser ``parse_signal_tags`` (schemas 3, 4 and 5)."""
    unknown = ('unknown', 'unscored')
    provenance = header or {}
    detail = {} if me is _ABSENT else _object(me)
    if detail is None:
        return unknown
    schema = detail.get('schema') if me is not _ABSENT else provenance.get('tag_schema')
    if type(schema) is not int or schema not in (3, 4, 5):
        return unknown
    status = detail.get('signal_status')
    reason = detail.get('signal_reason', detail.get('reason'))
    if schema == 3:
        status = _CLASSES.get(detail.get('signal_class') if isinstance(detail.get('signal_class'), str) else None)
        if status == 'unclassified' and reason == 'not_sampled':
            status = 'unscored'
    else:
        code = bg if schema == 5 else db
        if code is not _ABSENT:
            if type(code) is not int or code not in STATUS_CODES:
                return unknown
            coded = STATUS_CODES[code]
            if status is not None and status != coded:
                return unknown
            status = coded
        elif status is not None and status not in STATUS_CODES.values():
            return unknown
    if status not in STATUS_CODES.values():
        return unknown
    for code in (bg, db):
        if code is not _ABSENT and (type(code) is not int or STATUS_CODES.get(code) != status):
            return unknown
    structure_status = 'unscored'
    structure = detail.get('structure')
    if schema == 5 and isinstance(structure, dict):
        structure_status = structure.get('status')
        if structure_status not in ('supported', 'not_detected', 'unclassified', 'unscored') \
                or _number(structure.get('score')) is None:
            structure_status = 'unscored'
    return status, structure_status


def keeps_signal(read, signal: Mapping, provenance: Mapping) -> bool:
    """FiberBrowser ``record_keeps_signal`` with the given predicates (true ones only)."""
    if not any(signal.get(k) for k in SIGNAL_KEYS):
        return True

    def tag(name):
        try:
            return read.get_tag(name)
        except (KeyError, AttributeError):
            return _ABSENT
        except ValueError:
            return None                     # present but unreadable (e.g. a non-UTF-8 me): unknown, never an error
    status, structure = signal_status(tag('bg'), tag('me'), tag('db'), header=provenance)
    return not ((signal.get('hideBackground') and status == 'background')
                or (signal.get('excludeUnscored') and status in ('unscored', 'unknown'))
                or (signal.get('requireDetectable') and status != 'detectable')
                or (signal.get('requireStructure') and structure != 'supported'))


# ------------------------------------------------------------------ quality gates (FiberBrowser read_quality_filters)
KNOWN_QUAL_NAMES = {
    ('nuc', 3): ['nq', 'lq', 'rq'], ('tf', 3): ['tq', 'el', 'er'],
    ('nuc_sr', 3): ['q0', 'q1', 'q2'], ('tf_sr', 3): ['q0', 'q1', 'q2'], ('tf_sr', 5): ['q0', 'q1', 'q2', 'fi', 'fq'],
    ('tf_consensus', 4): ['tq', 'fi', 'fq', 'op'], ('tf_cross_consensus', 4): ['tq', 'fi', 'fq', 'op'],
    ('tf_consensus', 5): ['tq', 'fi', 'fq', 'op', 'sq'], ('tf_cross_consensus', 5): ['tq', 'fi', 'fq', 'op', 'sq'],
    ('tf_consensus', 6): ['tq', 'fi', 'fq', 'op', 'sq', 'q0'],
    ('tf_cross_consensus', 6): ['tq', 'fi', 'fq', 'op', 'sq', 'q0'],
    ('msp', 1): ['aq'], ('fp_v2', 1): ['nq'],
    # FiberBrowser drops the retired named-class byte (FiberHMM < 3.2.0): no gate can read it
    ('nucsz', 4): ['coarse', '', 'posterior', 'z'], ('nucsz', 3): ['coarse', 'posterior', 'z'],
    ('nucseg', 3): ['code', 'posterior_or_llr10', 'q_hat_minus_100_or_count'],
    ('nucreg', 2): ['score', 'period'], ('nucpatch', 3): ['score', 'period', 'flags'],
}
FIRE_QUALITY = 'aq'
NON_FIRE_MSP_QUALITY = 'hq'
FIRE_SAMPLE_READS = 2000
FIRE_MIN_SCORED_MSPS = 50
FIRE_MIN_ZERO_SHARE = 0.20
FIBERHMM_MAX_ZERO_SHARE = 0.01
FIRE_MATCH_TOLERANCE_BP = 1
_FT_VALUE_OPTIONS = frozenset({'-t', '--threads', '-F', '--filter', '-x', '--ftx', '--ml'})


def _layer_matches(filter_layer: str, layer_name: str) -> bool:
    return (filter_layer == '*' or filter_layer == layer_name
            or (filter_layer == 'fire' and layer_name == 'msp') or (filter_layer == 'msp' and layer_name == 'fire'))


def header_has_ft_fire(header) -> bool:
    from fiberhmm.scan.peaks_reads import _basename, _cl_tokens, _pg_family
    hdr = header.to_dict() if hasattr(header, 'to_dict') else dict(header or {})
    for pg in hdr.get('PG', []) or []:
        if not isinstance(pg, dict) or _pg_family(pg) != 'fibertools':
            continue
        tokens = _cl_tokens(pg.get('CL', ''))
        start = next((i + 1 for i, t in enumerate(tokens) if _basename(t) in ('ft', 'fibertools', 'fibertools-rs')), 1)
        skip = False
        for token in tokens[start:]:
            if skip:
                skip = False
                continue
            if token.startswith('-'):
                skip = token in _FT_VALUE_OPTIONS
                continue
            if len(token) >= 3 and 'fire'.startswith(token):
                return True
            break
    return False


def record_has_fire_group(record) -> bool:
    for tag in ('MA', 'Ma'):
        try:
            if record.has_tag(tag) and ';fire' in str(record.get_tag(tag)):
                return True
        except (AttributeError, KeyError, ValueError):
            pass
    return False


def _legacy_msps_match_ma(read, ma_msp, legacy) -> bool:
    from fiberhmm.scan.peaks_reads import read_legacy_is_molecular
    starts, lengths = _array_pair(read, 'as', 'al')
    if starts is None or ma_msp is None:
        return False
    lengths = [int(v) for v in lengths]
    starts = [int(v) for v in starts]
    rl = read.query_length or 0
    if read_legacy_is_molecular(read, legacy) and read.is_reverse and rl > 0:
        starts = [rl - (s + l) for s, l in zip(starts, lengths)]
    return sorted(zip(starts, lengths)) == sorted(zip((int(v) for v in ma_msp[0]), (int(v) for v in ma_msp[1])))


def file_fire_status(path) -> bool:
    """FiberBrowser ``fire_quality.file_fire_status``: whether the file's MSP scores are FIRE scores."""
    import pysam
    from fiberhmm.io.annotation_frame import ma_group_frame_of
    from fiberhmm.scan.peaks_reads import legacy_frame
    fire_group_seen, aq_values, header = False, [], None
    try:
        with pysam.AlignmentFile(str(path), 'rb', check_sq=False) as handle:
            header = handle.header
            legacy = legacy_frame(header)
            frame = ma_group_frame_of(header)
            for n, record in enumerate(handle.fetch(until_eof=True)):
                if n >= FIRE_SAMPLE_READS or len(aq_values) >= 20 * FIRE_MIN_SCORED_MSPS:
                    break
                if record_has_fire_group(record):
                    fire_group_seen = True
                    break
                ma_msp = ma_call_arrays(_read_ma_tags(record, frame), read_length=record.query_length or 0,
                                        is_reverse=bool(record.is_reverse)).get('msp')
                legacy_scored = record.has_tag('aq') and record.has_tag('as')
                if legacy_scored and (ma_msp is None or _legacy_msps_match_ma(record, ma_msp, legacy)):
                    aq_values.extend(int(v) for v in record.get_tag('aq'))
                elif ma_msp is not None:
                    aq_values.extend(int(v) for v in (ma_msp[2] or ()))
    except Exception:
        pass
    if fire_group_seen:
        return True
    if len(aq_values) >= FIRE_MIN_SCORED_MSPS:
        zeros = sum(1 for v in aq_values if v == 0) / len(aq_values)
        if zeros >= FIRE_MIN_ZERO_SHARE:
            return True
        if zeros <= FIBERHMM_MAX_ZERO_SHARE:
            return False
    return header is not None and header_has_ft_fire(header)


def _placeholder(values) -> bool:
    return bool(values) and all(v in (None, 0, 128) for v in values)


def _generic_keep(name: str, names: List[str], quals: List[List[int]], gates, fire_scored: bool) -> List[bool]:
    """``apply_quality_filters``'s layer rule for one MA group (``quals``: per interval, its quality bytes)."""
    n = len(quals)
    keep = [True] * n
    for g in gates:
        if not _layer_matches(g['layer'], name):
            continue
        qname, min_val = g['quality_name'], g['min_value']
        if qname not in names:
            if name in ('fire', 'msp') and qname == 'aq':
                continue
            if g['layer'] != '*':
                keep = [False] * n
            continue
        qi = names.index(qname)
        column = [q[qi] if qi < len(q) else None for q in quals]
        if not fire_scored and name in ('fire', 'msp') and qname == 'aq' and _placeholder(column):
            continue
        for i, v in enumerate(column):
            if v is None or v < min_val:
                keep[i] = False
    return keep


class _Section:
    __slots__ = ('text', 'name', 'strand', 'spec', 'tokens', 'valid', 'quals', 'names', 'head')

    def __init__(self, text):
        self.text = text
        head, _c, body = text.partition(':')
        si = _strand_index(head)
        self.head = head
        self.name, self.strand, self.spec = head[:si], head[si], head[si + 1:]
        self.tokens = [t for t in body.split(',')]
        # Annotation slots: tokens with a dash (malformed ones too, as AN counts them); AQ: valid ones.
        self.valid = []
        for t in self.tokens:
            s = t.strip()
            if not s or '-' not in s:
                continue
            try:
                a, b = map(int, s.split('-', 1))
                ok = True
            except ValueError:
                a = b = None
                ok = False
            self.valid.append((t, ok, a, b))
        self.quals = []
        self.names = []


def _rewrite_ma(read, tags, gates, fire_file: bool, legacy, protect_msp: bool = False, skip_nuc_nq: bool = False,
                min_fp_quality: int = 0) -> None:
    """Drop the MA intervals the quality gates reject, keeping AQ bytes and AN names aligned and every other
    group and tag as it was. A section left without intervals stays as an explicitly empty group (FiberBrowser
    keeps an emptied layer, so readers do not fall back to legacy tags)."""
    import array
    ma_tag, aq_tag, an_tag = tags
    ma = str(read.get_tag(ma_tag))
    if not ma_tag_is_spec(ma):
        return
    pieces = ma.split(';')
    sections = [_Section(p) if p else None for p in pieces[1:]]
    aq = _byte_list(read.get_tag(aq_tag)) if read.has_tag(aq_tag) else []
    an = None
    if read.has_tag(an_tag) and isinstance(read.get_tag(an_tag), str):
        an = [t if t != '.' else '' for t in read.get_tag(an_tag).split(',')] if read.get_tag(an_tag) else []
    # Short or missing AQ bytes: FiberBrowser's layer parser reads what is there (a missing byte fails a gate);
    # its footprint qualities (nq) exist only when every call has its bytes.
    cursor = 0
    for s in sections:
        if s is None:
            continue
        for _t, ok, _a, _b in s.valid:
            if ok:
                s.quals.append(aq[cursor:cursor + len(s.spec)])
                cursor += len(s.spec)
            else:
                s.quals.append(None)
    # FIRE scores on msp intervals (fire files): the msp's own aq byte, else the matching fire element's.
    frame = ma_group_frame_of_read(read) if ma_tag == 'MA' else 'all'
    rl = read.query_length or 0

    from fiberhmm.scan.peaks_reads import CigarCoordMapper
    mapper = CigarCoordMapper(read.cigartuples or (), read.reference_start)

    def ref_span(lo, hi):
        # FiberBrowser places both layers on the reference and matches them there (within 1 bp)
        a, b = mapper.aligned_query_interval_to_ref(lo, hi - 1)
        return None if a is None or b is None else (int(a), int(b))

    def seq_span(sec, a, b):
        lo, hi = a - 1, a - 1 + b
        if rl and read.is_reverse and (frame == 'all' or frame.is_molecular(sec.name, sec.strand)):
            lo, hi = rl - hi, rl - lo
        return ref_span(lo, hi)
    fire_scores = {}
    for s in sections:
        if s is not None and s.name == 'fire':
            for (_t, ok, a, b), q in zip(s.valid, s.quals):
                if ok:
                    # An unqualified fire group's elements count as 255; a declared byte that is missing reads 0.
                    span = seq_span(s, a, b)
                    if span is not None:
                        fire_scores[span] = int(q[0]) if q else (0 if s.spec else 255)
    legacy_scores = {}
    if fire_file and not fire_scores and ma_tag == 'MA' and not read.has_tag('Ma') and read.has_tag('aq'):
        from fiberhmm.scan.peaks_reads import read_legacy_is_molecular
        starts, lengths = _array_pair(read, 'as', 'al')
        # fibertools <= 0.12 FIRE on FiberHMM output rewrites only the aq of the MA's own stretches: its scores count
        # only when the whole legacy stream is those stretches (FiberBrowser legacy_msps_match_ma).
        ma_msp = ma_call_arrays((ma, aq, None, frame), read_length=rl, is_reverse=bool(read.is_reverse)).get('msp')
        if starts is not None and _legacy_msps_match_ma(read, ma_msp, legacy):
            rl = read.query_length or 0
            flip = read_legacy_is_molecular(read, legacy) and read.is_reverse and rl > 0
            scores = _byte_list(read.get_tag('aq'))
            for i, (s0, l0) in enumerate(zip(starts, lengths)):
                s0, l0 = int(s0), int(l0)
                q0 = scores[i] if i < len(scores) else 128      # an MSP without its aq: 128, no score
                if flip:
                    s0 = rl - (s0 + l0)
                span = ref_span(s0, s0 + l0)
                if span is not None:
                    legacy_scores[span] = int(q0)
    def match(scores, a, b):
        hit = scores.get((a, b))
        if hit is not None:
            return hit
        t = FIRE_MATCH_TOLERANCE_BP
        for ds in range(-t, t + 1):
            for de in range(-t, t + 1):
                hit = scores.get((a + ds, b + de))
                if hit is not None:
                    return hit
        return None
    nq_first = next((g for g in gates if _layer_matches(g['layer'], 'nuc') and g['quality_name'] == 'nq'), None)
    nq_floor = None if (nq_first is None or skip_nuc_nq) else nq_first['min_value']
    nuc_spec = next((s.spec for s in sections if s is not None and s.name == 'nuc'), None)
    nuc_rows = [q for s in sections if s is not None and s.name == 'nuc' and s.spec == nuc_spec for q in s.quals]
    nuc_complete = bool(nuc_spec) and bool(nuc_rows) and all(q is not None and len(q) == len(nuc_spec)
                                                             for q in nuc_rows)
    changed = False
    out_aq, masks = [], []
    new_pieces = [pieces[0]]
    for piece, s in zip(pieces[1:], sections):
        if s is None:
            new_pieces.append(piece)
            continue
        names = KNOWN_QUAL_NAMES.get((s.name, len(s.spec)), [f'q{i}' for i in range(len(s.spec))])
        quals = [q if q is not None else [] for q in s.quals]
        fire_scored = False
        if s.name == 'msp':
            if fire_file:
                fire_scored = True
                if 'aq' not in names:
                    # The FIRE score of each MSP (FiberBrowser apply_msp_quality_source): the matching fire element
                    # (fibertools 0.13), else the legacy as/al aq (fibertools <= 0.12 on FiberHMM's MA), else 0.
                    scores = fire_scores or legacy_scores
                    derived = []
                    for _t, ok, a, b in s.valid:
                        if not ok:
                            derived.append([0])
                            continue
                        span = seq_span(s, a, b)
                        derived.append([(match(scores, *span) if span is not None else None) or 0])
                    quals, names = derived, ['aq']
            elif 'aq' in names:
                names = [NON_FIRE_MSP_QUALITY if n == 'aq' else n for n in names]
        elif s.name == 'fire' and fire_file:
            fire_scored = True
            names = [FIRE_QUALITY] * len(s.spec)
        if quals and read.is_reverse and (read.query_length or 0) and \
                (frame == 'all' or frame.is_molecular(s.name, s.strand)):
            # A flipped molecular-frame reverse read: FiberBrowser swaps its left/right edge bytes into genomic
            # orientation before any gate reads them.
            li = names.index('el') if 'el' in names else (names.index('lq') if 'lq' in names else (
                names.index('q1') if s.name in ('nuc_sr', 'tf_sr') and 'q1' in names else -1))
            ri = names.index('er') if 'er' in names else (names.index('rq') if 'rq' in names else (
                names.index('q2') if s.name in ('nuc_sr', 'tf_sr') and 'q2' in names else -1))
            if li >= 0 and ri >= 0:
                swapped = []
                for q in quals:
                    q = list(q)
                    if li < len(q) and ri < len(q):
                        q[li], q[ri] = q[ri], q[li]
                    swapped.append(q)
                quals = swapped
        if protect_msp and s.name in ('msp', 'fire'):
            keep = [True] * len(quals)
        elif s.name == 'nuc':
            # The read's footprints, which every module reads: FiberBrowser gates them only by the first nq gate
            # (its other nuc gates act on the nucleosome layer's display, not on the footprints), and only when
            # every call of the merged nuc group has its quality bytes.
            keep = [True] * len(quals)
            floor = max(nq_floor or 0, int(min_fp_quality or 0))
            if floor and s.spec == nuc_spec and nuc_complete:
                # (min_fp_quality: the read track's footprint floor, applied before the nq gate)
                for i, q in enumerate(quals):
                    if q[0] < floor:
                        keep[i] = False
        else:
            keep = _generic_keep(s.name, names, quals, gates, fire_scored)
        masks.append(keep)
        if all(keep):
            new_pieces.append(piece)
        else:
            changed = True
            new_pieces.append(f'{s.head}:{",".join(v[0] for v, k in zip(s.valid, keep) if k)}')
        for (_t, ok, _a, _b), q, k in zip(s.valid, s.quals, keep):
            if ok and k:
                out_aq.extend(q)
    out_aq.extend(aq[cursor:])          # bytes past the last call (a malformed AQ) stay as they were
    if not changed:
        return
    updates = {ma_tag: (';'.join(new_pieces), 'Z')}
    if read.has_tag(aq_tag) or out_aq:
        updates[aq_tag] = (_qual_array(out_aq, read, aq_tag), None) if out_aq else None
    if an is not None:
        flat = [k for keep in masks for k in keep]
        kept_names = [n for n, k in zip(an, flat) if k] + an[len(flat):]
        updates[an_tag] = (','.join(n or '.' for n in kept_names), 'Z') if any(kept_names) else None
    from fiberhmm.io.ma_tags import replace_read_tags
    replace_read_tags(read, updates)


def _has_msp_calls(read) -> bool:
    """Whether the record carries accessibility calls a FIRE verdict reads (MA/Ma msp or fire intervals, or as/al)."""
    try:
        from fiberhmm.io.legacy_tags import array_tag_pair
        pair = array_tag_pair(read, 'as', 'al')
        if pair is not None and len(pair[0]):
            return True
        for tag in ('MA', 'Ma'):
            if not read.has_tag(tag):
                continue
            for section in str(read.get_tag(tag)).split(';')[1:]:
                head, _sep, body = section.partition(':')
                cut = _strand_index(head)
                if cut > 0 and head[:cut] in ('msp', 'fire') and body.strip(','):
                    return True
        return False
    except (KeyError, ValueError, TypeError):
        return True


def _qual_array(values, read, tag):
    """Quality values as the array the record stored them in (its typecode; bytes when it had none and they fit),
    so a rewrite never fails on values a byte cannot hold."""
    code = None
    try:
        code = getattr(read.get_tag(tag), 'typecode', None) if read.has_tag(tag) else None
    except (KeyError, ValueError):
        code = None
    values = [int(v) for v in values]
    if code is None or any(v < 0 for v in values) and code in ('B', 'H', 'I'):
        code = 'B' if all(0 <= v <= 255 for v in values) else ('H' if all(0 <= v <= 65535 for v in values) else
                                                              'I' if all(v >= 0 for v in values) else 'i')
    return array.array(code, values)


def _drop_incompatible_sections(read, tags) -> None:
    """Drop the nuc/msp sections whose quality spec differs from the first section of their name (FiberBrowser's
    ``ma_call_arrays`` and the gate's counts ignore them), with their AQ bytes and AN names."""
    ma_tag, aq_tag, an_tag = tags
    ma = str(read.get_tag(ma_tag))
    if not ma_tag_is_spec(ma):
        return
    pieces = ma.split(';')
    sections = [_Section(p) if p else None for p in pieces[1:]]
    first: Dict[str, str] = {}
    drop = []
    for s in sections:
        if s is None:
            drop.append(False)
            continue
        spec = first.setdefault(s.name, s.spec)
        drop.append(s.name in ('nuc', 'msp') and spec != s.spec)
    if not any(drop):
        return
    aq = _byte_list(read.get_tag(aq_tag)) if read.has_tag(aq_tag) else []
    an = None
    if read.has_tag(an_tag) and isinstance(read.get_tag(an_tag), str):
        an = read.get_tag(an_tag).split(',') if read.get_tag(an_tag) else []
    new_pieces, out_aq, out_an = [pieces[0]], [], []
    cursor = slot = 0
    for piece, s, gone in zip(pieces[1:], sections, drop):
        if s is None:
            new_pieces.append(piece)
            continue
        n_bytes = len(s.spec) * sum(1 for _t, ok, _a, _b in s.valid if ok)
        n_slots = len(s.valid)
        if not gone:
            new_pieces.append(piece)
            out_aq.extend(aq[cursor:cursor + n_bytes])
            if an is not None:
                out_an.extend(an[slot:slot + n_slots])
        cursor += n_bytes
        slot += n_slots
    out_aq.extend(aq[cursor:])
    updates = {ma_tag: (';'.join(new_pieces), 'Z')}
    if read.has_tag(aq_tag):
        updates[aq_tag] = (_qual_array(out_aq, read, aq_tag), None) if out_aq else None
    if an is not None:
        out_an.extend(an[slot:])
        updates[an_tag] = (','.join(out_an), 'Z') if any(n not in ('', '.') for n in out_an) else None
    from fiberhmm.io.ma_tags import replace_read_tags
    replace_read_tags(read, updates)


def _loses_call_groups(read, view) -> bool:
    """Whether normalizing ``read`` (into ``view``) left the annotation tag the read track reads (MA unless it is
    rejected beside an Ma, else Ma) without the non-empty call group it held."""
    try:
        tag = 'MA' if read.has_tag('MA') and (not read.has_tag('Ma') or ma_tag_is_spec(str(read.get_tag('MA')))) \
            else 'Ma'                                    # _read_ma_tags' choice
        if not read.has_tag(tag) or not _ma_has_call_group(str(read.get_tag(tag))):
            return False
        return not view.has_tag(tag) or not _ma_has_call_group(str(view.get_tag(tag)))
    except (KeyError, ValueError, TypeError):
        return False


def needs_normalizing(read) -> bool:
    """Whether ``normalize_annotations`` could change ``read`` (an MA FiberHMM cannot parse, or a repeated section)."""
    def plain(tag, check_spec):
        if not read.has_tag(tag):
            return True
        value = str(read.get_tag(tag))
        names = [p.partition(':')[0] for p in value.split(';')[1:]]
        heads = [n[:_strand_index(n)] if _strand_index(n) > 0 else n for n in names]
        return len(heads) == len(set(heads)) and (not check_spec or ma_tag_is_spec(value))
    return not (plain('MA', True) and plain('Ma', False))


def gate_reads_differently(read) -> bool:
    """Whether an active gate (any read filter on) could read ``read`` otherwise than a scan with every filter at its
    default: ``normalize_annotations`` would change it (an MA FiberHMM cannot parse, a repeated section), or the
    annotation tag the read track reads (MA, else Ma) holds no non-empty call group beside legacy calls (peaks' MA
    call rule then reads the legacy tags). Conservative: True when the tags cannot be read."""
    try:
        if needs_normalizing(read):
            return True
        tag = 'MA' if read.has_tag('MA') else 'Ma' if read.has_tag('Ma') else None
        if tag is None or _ma_has_call_group(str(read.get_tag(tag))):
            return False
        return any(read.has_tag(t) for t in ('ns', 'nl', 'as', 'al'))
    except Exception:
        return True


def normalize_annotations(read) -> None:
    """``RecordGate.normalize``'s rewrite, in place: an MA FiberHMM's parser rejects beside an Ma gives way to the Ma,
    and a repeated nuc/msp section with another quality spec is dropped with its AQ bytes and AN names."""
    from fiberhmm.io.ma_tags import replace_read_tags
    if read.has_tag('MA') and read.has_tag('Ma') and not ma_tag_is_spec(str(read.get_tag('MA'))):
        replace_read_tags(read, {t: None for t in ('MA', 'AQ', 'AN') if read.has_tag(t)})
    for tags in (('MA', 'AQ', 'AN'), ('Ma', 'Aq', 'An')):
        if read.has_tag(tags[0]):
            _drop_incompatible_sections(read, tags)


def _byte_list(value) -> list:
    """A quality tag's values, or [] for a scalar or string (a malformed tag has no quality evidence)."""
    if value is None or isinstance(value, (str, bytes, int, float)):
        return []
    try:
        return [int(v) for v in value]
    except (TypeError, ValueError):
        return []


def ma_group_frame_of_read(read):
    from fiberhmm.io.annotation_frame import ma_group_frame_of
    return ma_group_frame_of(read.header)


def _filter_legacy_pair(read, start_tag, length_tag, score_tag, extra_tags, keep_fn) -> None:
    import array
    starts, lengths = _array_pair(read, start_tag, length_tag)
    if starts is None or not read.has_tag(score_tag):
        return
    scores = _byte_list(read.get_tag(score_tag))
    if len(lengths) != len(starts) or not scores:
        return
    keep = [keep_fn(scores[i] if i < len(scores) else None) for i in range(len(starts))]
    if all(keep):
        return
    from fiberhmm.io.ma_tags import replace_read_tags

    def subset(tag):
        value = read.get_tag(tag)
        code = getattr(value, 'typecode', None) or ('I' if tag in (start_tag, length_tag) else 'B')
        vals = [v for v, k in zip(value, keep) if k]
        return (array.array(code, vals), None)
    updates = {t: subset(t) for t in (start_tag, length_tag)}
    updates[score_tag] = (_qual_array([v for v, k in zip(scores, keep) if k], read, score_tag), None)
    for t in extra_tags:
        if read.has_tag(t) and len(_byte_list(read.get_tag(t))) == len(keep):
            updates[t] = subset(t)
    replace_read_tags(read, updates)


# ------------------------------------------------------------------ the gate
class RecordGate:
    """The 3.3.1 read-policy filters for one scan: ``keeps(read)`` (the record filters) and ``transform(read)``
    (the quality gates, in place). Built per process from the read policy and the dataset paths."""

    def __init__(self, filters: Mapping, paths: Sequence[str] = ()):
        f = normalize_filters(filters)
        self.min_footprints = f['min_footprints']
        self.uncalled = f['uncalled']
        self.min_fp_quality = f['min_fp_quality']
        self.signal = f['signal']
        self.quality = f['quality']
        self.qcfail = f['qcfail']
        self.consensus_duplicates = f['consensus_duplicates']
        self.consensus_nonspanning = f['consensus_nonspanning']
        #: FiberBrowser's Max gap as a read filter (bp; None: off): a record whose first or last call lies further
        #: than this from its alignment end is left out (``terminal_gap_rejects``).
        self.max_terminal_gap = f['max_terminal_gap']
        #: The region a consensus load reads (``with_span``): with ``consensus_nonspanning`` 'exclude', a record
        #: must cover all of it to be evidence. None: no region (the key then leaves records alone).
        self.span: Optional[Tuple[int, int]] = None
        self.paths = [str(p) for p in paths]
        self.call_rule = self.min_footprints > 0 or self.uncalled == 'exclude' or self.min_fp_quality > 0
        self._headers: Dict[int, tuple] = {}
        self._digests: Optional[Dict[str, List[str]]] = None
        self._fire: Dict[str, bool] = {}
        self._nuc_gate: Optional['RecordGate'] = None
        import threading
        self._lock = threading.Lock()

    def receipt(self) -> dict:
        """The gate's filters that differ from their defaults, canonical (what evidence provenance records)."""
        values = dict(min_footprints=self.min_footprints, uncalled=self.uncalled, min_fp_quality=self.min_fp_quality,
                      signal=self.signal, quality=self.quality, qcfail=self.qcfail,
                      consensus_duplicates=self.consensus_duplicates,
                      consensus_nonspanning=self.consensus_nonspanning, max_terminal_gap=self.max_terminal_gap)
        return copy.deepcopy({k: v for k, v in values.items() if v != FILTER_DEFAULTS[k]})

    @property
    def active(self) -> bool:
        """Whether the gate applies any read-track filter. ``consensus_duplicates`` alone acts only in the consensus
        loaders (``keeps_evidence``): it does not switch on the read track's way of reading records (``normalize``,
        the nuc module's no-data datasets), and neither does a gate built with every key at its default."""
        return any(k not in CONSENSUS_ONLY for k in self.receipt())

    @property
    def filters_records(self) -> bool:
        return self.call_rule or bool(self.signal) or self.qcfail == 'exclude' or \
            self.consensus_duplicates == 'exclude' or self.consensus_nonspanning == 'exclude' or \
            self.max_terminal_gap is not None

    @property
    def transforms(self) -> bool:
        return bool(self.quality) or self.min_fp_quality > 0

    # -- per-header context, cached per header object
    def _context(self, header):
        hit = self._headers.get(id(header))
        if hit is not None and hit[0] is header:
            return hit[1]
        from fiberhmm.io.annotation_frame import ma_group_frame_of
        ctx = dict(frame=ma_group_frame_of(header), provenance=signal_header(header) if self.signal else {})
        if len(self._headers) > 64:
            self._headers.clear()
        self._headers[id(header)] = (header, ctx)
        return ctx

    def keeps(self, read, emptiness: bool = True) -> bool:
        """Whether the read-track filters keep the record. ``emptiness=False``: leave the nq gate's whole-row removal
        to the caller (peaks tiles with its own options, e.g. terminal gaps shown)."""
        if self.qcfail == 'exclude' and read.is_qcfail:
            from fiberhmm.inference.chimeras import is_marked_chimera
            if not is_marked_chimera(read):
                return False
        ctx = self._context(read.header)
        if self.signal and not keeps_signal(read, self.signal, ctx['provenance']):
            return False
        # the record as the read track reads it (normalize: an unusable MA gives way to Ma, incompatible repeated
        # sections are left out), for the call rule and the nq gate
        view = self._normalized_view(read)
        if view is not read and _loses_call_groups(read, view):
            # Its only calls sit in repeated sections with another quality spec, which the read track ignores: it
            # has no usable call, and no reader can read it as the read track does (dropping the sections leaves
            # stale legacy tags readable; keeping them gives the decoders calls the read track never shows).
            return False
        read = view
        if self.call_rule and 'legacy' not in ctx:
            from fiberhmm.scan.peaks_reads import legacy_frame
            ctx['legacy'] = legacy_frame(read.header)
        if self.call_rule and not passes_call_rule(read, ctx['frame'], uncalled=self.uncalled,
                                                   min_footprints=self.min_footprints,
                                                   min_fp_quality=self.min_fp_quality, legacy=ctx['legacy']):
            return False
        if self.max_terminal_gap is not None and self.terminal_gap_rejects(read):
            return False
        # a record whose row the nq gate takes away measures nothing for any reader (FiberBrowser draws no row)
        return not (emptiness and self._emptied(read))

    def terminal_gap_rejects(self, read) -> bool:
        """Whether FiberBrowser's Max gap rule (``max_terminal_gap``) leaves the record out: its read loader's
        decision (signal_bam_input.terminal_gap_rejected, compact_read_loader's terminal_gap_rejected_out), ported:
        the first or last call (footprints at Min footprint quality, MA calls and read-end calls included) lies
        further than Max gap from the alignment end, and the record is no explicit-evidence row (a supplementary at
        Min footprint quality 0 keeps its row; a hard-clipped one is judged by its own calls, scoped as the browser's
        record-scoped load scopes it). QC-fail records and
        duplicates are judged like any other (the browser's loader reads them all). ``read``: as the read track reads
        it (normalized)."""
        gap = self.max_terminal_gap
        if gap is None:
            return False
        return self._terminal_gap_probe(read, int(gap))

    def terminal_gap_measure(self, read):
        """What decides ``terminal_gap_rejects`` for ``read`` at every Max gap, at this gate's Min footprint quality:
        None when no Max gap rejects it (never judged, or an explicit-evidence row), ``math.inf`` when every Max gap
        does (Min footprint quality failed every footprint), else its terminal gap ``g`` (bp): Max gap ``T`` > 0
        rejects it exactly when ``g > T``. ``read``: as ``terminal_gap_rejects`` takes it."""
        measured: list = []
        self._terminal_gap_probe(read, 1, measured)
        return measured[0] if measured else None

    def _terminal_gap_probe(self, read, gap: int, measured=None) -> bool:
        if read.is_unmapped or read.is_secondary or read.reference_end is None:
            return False          # the browser's loader reads no unmapped or secondary record (never judged)
        from fiberhmm.scan.peaks_reads import TERMINAL_GAP_THRESHOLD, _record_tiles, legacy_frame, lift_hidden_predicate
        ctx = self._context(read.header)
        if 'legacy' not in ctx:
            ctx['legacy'] = legacy_frame(read.header)
        if 'lift_hidden' not in ctx:
            ctx['lift_hidden'] = lift_hidden_predicate(read.header)
        rejected: list = []
        try:
            if read.is_supplementary:
                read = _scope_hard_clipped(read)
                if read is None:
                    return False          # a record the browser's load cannot scope: hidden there, not judged
            if ctx['lift_hidden'] is not None and ctx['lift_hidden'](read):
                return False              # an unrepaired lift's ex-supplementary: the browser's loader skips it (E10)
            # FiberBrowser's _GAP_LOAD (a record-scoped load): no hidden-gap geometry, no read-end stub drop, Min
            # footprint quality
            _record_tiles(read, int(read.reference_start), int(read.reference_end), legacy=ctx['legacy'],
                          group_frame=ctx['frame'], hide_terminal_gaps=False,
                          terminal_gap_threshold=TERMINAL_GAP_THRESHOLD, short_terminal_footprint_bp=0,
                          min_fp_quality=self.min_fp_quality, molecular_layers=frozenset(), ma_call_rule=True,
                          terminal_gap_rule=int(gap), gap_rejected=rejected, record_scoped=True,
                          gap_measured=measured)
        except Exception:
            if measured is not None:
                measured.clear()
            return False
        return bool(rejected)

    def _normalized_view(self, read):
        """``read``, or a normalized copy when ``normalize`` would change it (the caller's record is not changed)."""
        if not self.active:
            return read
        try:
            if not needs_normalizing(read):
                return read
            import pysam
            copy_ = pysam.AlignedSegment.fromstring(read.to_string(), read.header)
        except (KeyError, ValueError, TypeError, AttributeError):
            return read
        self.normalize(copy_)
        return copy_

    def keeps_evidence(self, read) -> bool:
        """``keeps`` for the consensus loaders (fp and nfr evidence, ``load_bam_payload``, the sampling scan), which
        admit duplicates unless ``consensus_duplicates`` is 'exclude'. Other readers follow their own duplicate
        rule (the read policy's ``duplicates``, peaks' ``include_duplicates``). A record whose row the nq gate takes
        away (``quality_emptied``) is no evidence either."""
        if self.consensus_duplicates == 'exclude' and read.is_duplicate:
            return False
        if self.consensus_nonspanning == 'exclude' and self.span is not None and (
                read.reference_start > self.span[0] or (read.reference_end or read.reference_start) < self.span[1]):
            return False          # Spanning reads only (FiberBrowser's Find classes cohort, audit 63 B-H8)
        return self.keeps(read)

    def with_span(self, start: int, end: int) -> 'RecordGate':
        """This gate for a consensus load of ``[start, end)`` (the region ``consensus_nonspanning`` asks records to
        cover); the gate itself when the key is at its default."""
        if self.consensus_nonspanning != 'exclude':
            return self
        out = copy.copy(self)
        out.span = (int(start), int(end))
        return out

    def _fire_file(self, header, path=None) -> bool:
        if path is None:
            if self._digests is None:
                # Gates are shared within a process (reads.record_gate): build the header map privately and publish
                # it whole, under a lock, so a concurrent lookup never reads a partial map.
                with self._lock:
                    if self._digests is None:
                        import pysam
                        digests: Dict[str, List[str]] = {}
                        for p in self.paths:
                            try:
                                with pysam.AlignmentFile(p, 'rb', check_sq=False) as bam:
                                    digests.setdefault(hashlib.sha256(str(bam.header).encode()).hexdigest(),
                                                       []).append(p)
                            except (OSError, ValueError):
                                continue
                        self._digests = digests
            ctx = self._context(header)
            if 'fire' not in ctx:
                # A record without its file (a calibration sample): the files with its header. Files sharing a header
                # but not a FIRE verdict cannot be told apart, and the scan refuses rather than guess.
                paths = self._digests.get(hashlib.sha256(str(header).encode()).hexdigest()) or []
                verdicts = {self._fire_file(header, p) for p in paths}
                if len(verdicts) > 1:
                    raise ValueError('read_policy.filters.quality: input BAMs with identical headers differ in '
                                     'whether their MSP scores are FIRE scores; give them distinct headers or scan '
                                     'them separately')
                ctx['fire'] = verdicts.pop() if verdicts else header_has_ft_fire(header)
            return ctx['fire']
        import os
        try:
            st = os.stat(path)
            key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
        except OSError:
            key = (path,)
        if key not in self._fire:
            self._fire[key] = file_fire_status(path)
        return self._fire[key]

    def needs_fire_verdict(self) -> bool:
        """Whether a gate reads the file's FIRE verdict: one on msp/fire intervals that names a score the verdict
        renames or derives (aq, hq) or a generic byte (q0, q1, ...). A wildcard gate on another name (``*/tq``) acts
        the same in FIRE and other files, so it needs no verdict (and no refusal of ambiguous files)."""
        for g in self.quality:
            if not (_layer_matches(g['layer'], 'msp') or _layer_matches(g['layer'], 'fire')):
                continue
            name = g['quality_name']
            if name in (FIRE_QUALITY, NON_FIRE_MSP_QUALITY) or re.fullmatch(r'q\d+', name):
                return True
            if g['layer'] != '*':
                return True      # a named msp/fire gate on a missing name fails closed either way, but stay exact
        return False

    def nq_gate(self) -> int:
        """The footprint nq floor of the nuc/nq gates (0: none): FiberBrowser hides such footprints from a read's
        tiling, leaving their span unmeasured (``fiberhmm.scan.peaks_reads.compact_rows`` applies it there)."""
        first = next((g for g in self.quality if _layer_matches(g['layer'], 'nuc') and g['quality_name'] == 'nq'), None)
        return first['min_value'] if first else 0

    def quality_emptied(self, read) -> bool:
        """Whether the nq gate takes away the record's row: peaks' tiling of the whole record (the read track's,
        terminal gaps hidden) has tiles without the gate and none with it. The read track then draws no row, so the
        record measures nothing: the survey gives it no callable coverage and the consensus loaders no evidence
        unit. A record with a linker left keeps its row; its gated footprints are holes."""
        if not self.nq_gate() or read.is_unmapped or read.reference_end is None:
            return False
        return self._emptied(self._normalized_view(read))

    def _emptied(self, read) -> bool:
        floor = self.nq_gate()
        if not floor or read.is_unmapped or read.reference_end is None:
            return False
        from fiberhmm.scan.peaks_reads import (SHORT_TERMINAL_FOOTPRINT_BP, TERMINAL_GAP_THRESHOLD, _record_tiles,
                                               legacy_frame)
        ctx = self._context(read.header)
        if 'legacy' not in ctx:
            ctx['legacy'] = legacy_frame(read.header)
        opts = dict(legacy=ctx['legacy'], group_frame=ctx['frame'], hide_terminal_gaps=True,
                    terminal_gap_threshold=TERMINAL_GAP_THRESHOLD, short_terminal_footprint_bp=SHORT_TERMINAL_FOOTPRINT_BP,
                    molecular_layers=frozenset(), ma_call_rule=True, terminal_gap_rule=self.max_terminal_gap)
        lo, hi = int(read.reference_start), int(read.reference_end)
        try:
            if read.is_supplementary and any(op == 5 for op, _n in read.cigartuples or []):
                # peaks draws a hard-clipped supplementary as one neutral tile whatever its calls: it measures
                # nothing once the gate removes its every call (Codex E5)
                return self._gates_every_call(read, ctx)
            # tiles of the record's own calls, and none once the policy's footprint floor and nq gate apply
            if _record_tiles(read, lo, hi, nq_gate=floor, min_fp_quality=self.min_fp_quality, **opts):
                return False
            if _record_tiles(read, lo, hi, nq_gate=0, min_fp_quality=0, **opts):
                return True
            # No row either way (the terminal-gap rule takes a lone call's row too): the gate empties the record
            # when it removes every footprint call the record has (Codex E4, A-H6).
            return self._gates_every_call(read, ctx)
        except Exception:
            return False

    def _gates_every_call(self, read, ctx) -> bool:
        """Whether the record has nucleosome calls (its MA nuc group, else ns/nl: per family, as the read track
        reads them) and the policy's floor and nq gate remove every one. A record whose footprints are the
        stretches between its MSPs keeps them (the gates leave its MSPs alone). Only the nucleosome gates apply
        here, so no file's FIRE verdict is needed."""
        def calls(r):
            arrays = ma_call_arrays(_read_ma_tags(r, ctx['frame']), read_length=r.query_length or 0,
                                    is_reverse=bool(r.is_reverse))
            if 'nuc' in arrays:
                return len(arrays['nuc'][0])
            starts, _l = _array_pair(r, 'ns', 'nl')
            return None if starts is None else len(starts)
        before = calls(read)
        if not before:
            return False
        if self._nuc_gate is None:
            self._nuc_gate = RecordGate({'min_fp_quality': self.min_fp_quality,
                                         'quality': [dict(g, layer='nuc') for g in self.quality
                                                     if _layer_matches(g['layer'], 'nuc')]}, self.paths)
        import pysam
        gated = pysam.AlignedSegment.fromstring(read.to_string(), read.header)
        self._nuc_gate.transform(gated)
        return not calls(gated)

    def normalize(self, read) -> None:
        """Make a gated record's MA what FiberBrowser's read track reads, in place (after the record's identity is
        taken), so every module reads the calls the gate counted: an MA FiberHMM's parser rejects beside an Ma gives
        way to the Ma, and a repeated nuc/msp section with another quality spec (which the read track and the gate
        ignore) is dropped with its AQ bytes and AN names. A record the rules leave alone is not touched."""
        if not self.active:
            return
        try:
            normalize_annotations(read)
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError, struct.error):
            return                              # a record it cannot rewrite is read as it is

    def transform(self, read, path=None, skip_nuc_nq: bool = False) -> None:
        """Apply the quality gates to ``read`` in place (MA/Ma groups, and the legacy tags readers fall back to),
        after ``normalize``. ``skip_nuc_nq``: leave the nucleosome calls to the caller's own nq gate (``nq_gate``)."""
        self.normalize(read)
        if not self.transforms:
            return
        from fiberhmm.scan.peaks_reads import legacy_frame
        header = read.header
        ctx = self._context(header)
        needs_fire = self.needs_fire_verdict()
        # the FIRE verdict only for a record with MSP calls to gate (a nucleosome-only record needs none)
        fire_file = self._fire_file(header, path) if needs_fire and _has_msp_calls(read) else False
        if 'legacy' not in ctx:
            ctx['legacy'] = legacy_frame(header)
        arrays = ma_call_arrays(_read_ma_tags(read, ctx['frame']), read_length=read.query_length or 0,
                                is_reverse=bool(read.is_reverse))
        has_ma_nuc, has_ma_msp = 'nuc' in arrays, 'msp' in arrays
        # A record whose footprints are the stretches between its MSPs (no MA nuc group, no ns/nl): FiberBrowser
        # derives its footprints before the gates run, so its MSPs are not gated here (dropping one would turn an
        # accessible stretch into a footprint for every reader that takes the complement).
        protect_msp = not has_ma_nuc and _array_pair(read, 'ns', 'nl')[0] is None
        for tags in (('MA', 'AQ', 'AN'), ('Ma', 'Aq', 'An')):
            if read.has_tag(tags[0]):
                _rewrite_ma(read, tags, self.quality, fire_file, ctx['legacy'], protect_msp, skip_nuc_nq,
                            0 if skip_nuc_nq else self.min_fp_quality)
        if (has_ma_nuc and not skip_nuc_nq) or has_ma_msp:
            # MA is authoritative for the families it carries (FiberBrowser never reads ns/nl beside an MA nuc
            # group, nor as/al beside an MA msp group). A reader that treats an emptied group as absent must not
            # fall back to the legacy calls the gates rejected: drop them from the record the modules read.
            from fiberhmm.io.ma_tags import replace_read_tags
            drop = {}
            if has_ma_nuc and not skip_nuc_nq:
                drop.update({t: None for t in ('ns', 'nl', 'nq', 'lq', 'rq') if read.has_tag(t)})
            if has_ma_msp:
                drop.update({t: None for t in ('as', 'al', 'aq') if read.has_tag(t)})
            if drop:
                replace_read_tags(read, drop)
        floor, mfq = self.nq_gate(), self.min_fp_quality
        if (floor or mfq) and not has_ma_nuc and not skip_nuc_nq:
            # legacy footprints: min_fp_quality drops a scored footprint below it (an unscored one stays); the nq
            # gate keeps only scored footprints reaching it (FiberBrowser map_tagged_footprints, then
            # apply_quality_filters)
            _filter_legacy_pair(read, 'ns', 'nl', 'nq', ('lq', 'rq'),
                                lambda q: (q is None or q >= mfq) and (not floor or (q is not None and q >= floor)))
        msp_gates = [g for g in self.quality if _layer_matches(g['layer'], 'msp')]
        if msp_gates and not has_ma_msp and not protect_msp:
            # Legacy MSPs (no MA msp group) under the msp/fire layer rules. A FIRE file scores each by its aq (128
            # when its byte is missing; 0 for every MSP of a record without aq); elsewhere aq is renamed hq.
            starts, lengths = _array_pair(read, 'as', 'al')
            if starts is not None and len(starts):
                has_aq = read.has_tag('aq')
                raw = _byte_list(read.get_tag('aq')) if has_aq else []
                if fire_file:
                    quals = [[raw[i] if i < len(raw) else 128] if has_aq else [0] for i in range(len(starts))]
                    names = ['aq']
                else:
                    quals = [[raw[i]] if i < len(raw) else [] for i in range(len(starts))]
                    names = [NON_FIRE_MSP_QUALITY] if has_aq else []
                keep = _generic_keep('msp', names, quals, msp_gates, fire_file)
                if not all(keep):
                    from fiberhmm.io.ma_tags import replace_read_tags
                    updates = {'as': (array.array('I', [int(v) for v, k in zip(starts, keep) if k]), None),
                               'al': (array.array('I', [int(v) for v, k in zip(lengths, keep) if k]), None)}
                    if has_aq:
                        updates['aq'] = (_qual_array([v for v, k in zip(raw, keep) if k], read, 'aq'), None)
                    replace_read_tags(read, updates)

    def admit(self, read, path=None) -> bool:
        """``keeps`` then ``transform``: for readers that do not compute a record's identity."""
        if not self.keeps(read):
            return False
        self.transform(read, path)
        return True


def _scope_hard_clipped(read):
    """FiberBrowser's ``scope_hard_clipped_supplementary`` for the calls (a record-scoped load): a soft-clipped record
    as it is; a hard-clipped one whose tags describe its stored SEQ (or that has none) as it is, one whose tags
    describe the molecule on a copy whose hard clips become soft clips of ``N``; None when the scope is undecidable."""
    from fiberhmm.io.graph_lift import annotation_scope
    cigar = read.cigartuples or ()
    left = int(cigar[0][1]) if cigar and cigar[0][0] == 5 else 0
    right = int(cigar[-1][1]) if len(cigar) > 1 and cigar[-1][0] == 5 else 0
    if not (left or right):
        return read
    seq = read.query_sequence or ''
    partial = len(seq) or int(read.query_length or 0)
    scope = annotation_scope(read, partial, left + partial + right)
    if scope is None or (scope == 'whole' and not seq):
        return None
    if scope != 'whole':
        return read
    import pysam
    copy_ = pysam.AlignedSegment.fromstring(read.to_string(), read.header)
    new = list(copy_.cigartuples)
    if left:
        new[0] = (4, left)
    if right:
        new[-1] = (4, right)
    copy_.cigartuples = new
    copy_.query_sequence = 'N' * left + seq + 'N' * right
    return copy_


def make_gate(filters: Mapping, paths: Sequence[str] = ()) -> Optional[RecordGate]:
    """The gate of ``filters``, or None when every 3.3.1 key is at its default (3.3.0 behaviour)."""
    if all(is_default(k, filters.get(k, v)) for k, v in FILTER_DEFAULTS.items()):
        return None
    gate = RecordGate(filters, paths)
    return gate if (gate.filters_records or gate.transforms) else None
