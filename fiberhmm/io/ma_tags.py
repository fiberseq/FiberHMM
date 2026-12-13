"""Writer + parser for the fiberseq Molecular Annotation BAM tag spec.

Spec: https://github.com/fiberseq/Molecular-annotation-spec

Annotation types emitted by FiberHMM. All use the ``.`` (unknown) strand
field, matching fibertools: nucleosomes, MSPs and TF footprints are
strand-agnostic molecular features. (The parser also accepts ``+``/``-`` so
tags written by FiberHMM <= 2.13.1, which used ``+``, still read back.)
  - ``nuc.Q``    nucleosomes (>= unify_threshold bp) without nucleosome
                 recall. Quality byte = ``nq`` (HMM posterior mean x255, the
                 input's ``nq`` carried through, or 0). With nucleosome recall
                 (the fiberhmm-call default) the layer is ``nuc.QQQ``
                 (``nq, el, er``), where ``nq`` is LLR x10 like ``tq``.
  - ``msp.``     methylase-sensitive patches (no quality).
  - ``tf.QQQ``   recaller TF footprints. Quality bytes per call:
                 (``tq``, ``el``, ``er``) = (LLR-derived score,
                 left-edge sharpness, right-edge sharpness).
  - ``ddda_mcg.`` complete CpG islands assigned a confident molecule-specific
                   methylated state by DddA contrast (no quality bytes).
  - ``ddda_ucg.`` complete CpG islands assigned a confident molecule-specific
                   unmethylated state (no quality bytes). Written by
                   ``fiberhmm-tag-m5c``; DddA CpG-aware recall keeps CpG
                   observations only inside these spans.
  - ``deam+`` / ``deam-`` CT- and GA-strand coverage of a both-strand
                   consensus read from ``fiberhmm-pair``/``fiberhmm-merge``
                   (no quality bytes).
  - ``ddda_mcg+/-`` and ``ddda_mcg_hemi+/-`` are accepted for compatibility
                    with older experimental per-CpG/cross-strand outputs; the
                    production island caller does not emit them.

tq encoding
-----------

``tq = min(255, round(LLR * 10))``. LLR is the cumulative log-likelihood
ratio (nats) of the protected versus accessible hypothesis under the selected
emission table.

  - tq =  50  -> LLR =  5  nats (likelihood ratio ~ 148:1)
  - tq = 100  -> LLR = 10  nats (LR ~ 22,000:1)
  - tq = 255  -> LLR >= 25.5 nats (LR >= 1.2e11, saturated)

Mnemonic: every 23 tq points adds one order of magnitude to the likelihood
ratio. The default floor is enzyme/model specific (for example, DddA uses
``tq >= 70``). TQ is continuous model evidence, not a posterior probability or
calibrated false-discovery rate. Because a recalibrated emission table changes
the LLR scale, TQ values should not be compared numerically across model
versions without an explicit calibration analysis.

el / er (edge sharpness) encoding
---------------------------------

For each call boundary, the recaller emits the **conservative** boundary
(immediately past the last informative miss). The true boundary may
extend up to the terminating hit (the bp after the call). The gap
between these two positions is the edge ambiguity:

  ambiguity = (terminating_hit_bp) - (conservative_boundary_bp)

Encoded as:

  edge_q = round(255 * max(0, 1 - ambiguity / EDGE_AMBIGUITY_SAT))

where ``EDGE_AMBIGUITY_SAT = 30`` bp. Sharp edges (hit immediately
adjacent to the call boundary) score 255. Calls whose terminating hit
is >= 30 bp away from the conservative boundary score 0 (size estimate
is ambiguous to the upper end of that 30 bp range).
"""
from __future__ import annotations

import array
from typing import List, Optional, Sequence, Tuple

TQ_SCALE = 10.0          # tq = round(LLR * TQ_SCALE); saturates at LLR=25.5 nats
EDGE_AMBIGUITY_SAT = 30  # bp; el/er = 0 at ambiguity >= this
DDDA_MCG_FEATURE = 'ddda_mcg'
DDDA_UCG_FEATURE = 'ddda_ucg'
DDDA_MCG_HEMI_FEATURE = 'ddda_mcg_hemi'


# Groups fiberhmm-scan derives from the calls (nucleosome size classes and
# segments, per-molecule scalars, hit states). They describe the calls they were
# computed from, so every writer that regenerates nuc/msp/tf drops them. The
# registry is fiberhmm.io.scan_ma.SCAN_MA_GROUPS; these are its v1 names.
_SCAN_MA_GROUPS_V1 = frozenset({'fpcls', 'nfrvar', 'nfrmol', 'nucsz', 'nucseg', 'nucmol', 'nucreg',
                                'nucpatch', 'nucgeo'})


def derived_ma_groups() -> frozenset:
    """MA groups dropped whenever the calls they were derived from are rewritten."""
    try:
        from fiberhmm.io.scan_ma import SCAN_MA_GROUPS
    except ImportError:
        return _SCAN_MA_GROUPS_V1
    return frozenset(SCAN_MA_GROUPS) | _SCAN_MA_GROUPS_V1


def drop_derived_groups(read) -> int:
    """Remove the call-derived scan groups (:func:`derived_ma_groups`) from a
    read's FiberHMM ``MA``, with their AQ bytes and AN names; every other group
    is kept verbatim. Returns the number of intervals removed. A read whose AQ
    does not match its MA quality specs is left unchanged (its bytes cannot be
    realigned safely)."""
    return drop_ma_groups(read, derived_ma_groups()) or 0


def drop_ma_groups(read, features) -> Optional[int]:
    """Remove the MA groups whose feature is in ``features`` from a read's
    FiberHMM ``MA``, with their AQ bytes and AN names; every other group is
    kept verbatim. Returns the number of intervals removed, or None (read
    unchanged) when its AQ does not match its MA quality specs."""
    if not hasattr(read, 'has_tag') or not read.has_tag('MA'):
        return 0
    derived = frozenset(features)
    ma = str(read.get_tag('MA'))
    sections = [x for x in ma.split(';')[1:] if x]
    heads = [x.partition(':')[0] for x in sections]

    def feature(head):
        for i, ch in enumerate(head):
            if ch in '.+-':
                return head[:i], head[i + 1:]
        return head, ''
    feats = [feature(h) for h in heads]
    if not any(f in derived for f, _q in feats):
        return 0
    counts = [sum(bool(t) for t in x.partition(':')[2].split(',')) for x in sections]
    aq = list(read.get_tag('AQ')) if read.has_tag('AQ') else []
    if len(aq) != sum(len(q) * n for (_f, q), n in zip(feats, counts)):
        return None
    names = parse_an_tag(str(read.get_tag('AN'))) if read.has_tag('AN') else None
    if names is not None and len(names) != sum(counts):
        names = None
    keep_s, keep_q, keep_n, removed = [], [], [], 0
    qi = ni = 0
    for sec, (f, q), n in zip(sections, feats, counts):
        nq = len(q) * n
        if f in derived:
            removed += n
        else:
            keep_s.append(sec)
            keep_q.extend(aq[qi:qi + nq])
            if names is not None:
                keep_n.extend(names[ni:ni + n])
        qi += nq
        ni += n
    if keep_s:
        read.set_tag('MA', ';'.join([ma.split(';', 1)[0], *keep_s]), value_type='Z')
        read.set_tag('AQ', array.array('B', keep_q) if keep_q else None)
        if names is not None and any(keep_n):
            read.set_tag('AN', format_an_tag(keep_n), value_type='Z')
        elif read.has_tag('AN'):
            read.set_tag('AN', None)
    else:
        for tag in ('MA', 'AQ', 'AN'):
            if read.has_tag(tag):
                read.set_tag(tag, None)
    return removed


def llr_to_tq(llr: float) -> int:
    """Encode an LLR (nats) into the tq quality byte."""
    return max(0, min(255, int(round(llr * TQ_SCALE))))


def tq_to_llr(tq: int) -> float:
    """Inverse of llr_to_tq."""
    return tq / TQ_SCALE


def ambiguity_to_edge(ambiguity_bp: int) -> int:
    """Encode an edge-ambiguity (bp) into the el/er quality byte."""
    if ambiguity_bp <= 0:
        return 255
    if ambiguity_bp >= EDGE_AMBIGUITY_SAT:
        return 0
    return int(round(255 * (1 - ambiguity_bp / EDGE_AMBIGUITY_SAT)))


def flip_interval_frame(start: int, length: int, read_length: int) -> Tuple[int, int]:
    """Convert a (start, length) interval between the SEQ (forward-reference) and
    molecular (original-fiber) coordinate frames of a reverse-mapped read.

    pysam ``query_sequence`` / FiberHMM internals work in SEQ frame (the BAM SEQ
    field, forward-reference). fibertools and the Molecular-annotation spec store
    ``ns/nl/as/al`` and ``MA`` in molecular frame (original read, 5'->3' as
    sequenced). For a reverse-mapped read those frames are reverse complements,
    so an interval ``[s, s+l)`` in one frame is ``[L-(s+l), L-s)`` in the other.

    This mapping is its own inverse (SEQ<->molecular), so the same call converts
    either direction. Forward reads need no conversion (frames coincide).
    """
    return (int(read_length) - (int(start) + int(length)), int(length))


def _read_length_of(read) -> int:
    """Best-effort read (query) length across pysam reads and lightweight stubs."""
    n = getattr(read, 'query_length', None)
    if n:
        return int(n)
    seq = getattr(read, 'query_sequence', None)
    if seq:
        return len(seq)
    infer = getattr(read, 'infer_read_length', None)
    if callable(infer):
        try:
            v = infer()
            if v:
                return int(v)
        except Exception:
            pass
    return 0


def flip_intervals_to_seq(starts, lengths, read) -> Tuple[List[int], List[int]]:
    """Flip molecular-frame ``ns/nl`` (or ``as/al``) read off a FiberHMM-tagged
    BAM back into SEQ (query_sequence) frame for internal processing / reference
    mapping. Coordinates only -- order is preserved, so any aligned per-interval
    quality array (``nq``/``aq``) read in the same order stays aligned. No-op for
    forward reads (the frames coincide)."""
    s = [int(x) for x in starts]
    length_list = [int(x) for x in lengths]
    if not s or not getattr(read, 'is_reverse', False):
        return s, length_list
    read_length = _read_length_of(read)
    if not read_length:
        return s, length_list
    flipped = [flip_interval_frame(a, b, read_length)
               for a, b in zip(s, length_list)]
    return [f[0] for f in flipped], [f[1] for f in flipped]


def split_circular_interval(start: int, length: int,
                            read_length: int) -> List[Tuple[int, int]]:
    """Split a molecular interval into MA-valid linear pieces.

    Input intervals are 0-based start + length on a circular molecule. Output
    pieces are 0-based start + length with every piece contained in
    ``[0, read_length)``. Non-wrapping intervals return one piece; wrapping
    intervals return the start-of-read piece first, then the end-of-read piece.
    """
    start = int(start)
    length = int(length)
    read_length = int(read_length)
    if length <= 0 or read_length <= 0:
        return []
    if length >= read_length:
        return [(0, read_length)]

    start %= read_length
    end = start + length
    if end <= read_length:
        return [(start, length)]

    return [(0, end - read_length), (start, read_length - start)]


def interval_wraps(start: int, length: int, read_length: int) -> bool:
    """Return whether an interval crosses the circular read origin."""
    if int(length) <= 0 or int(read_length) <= 0:
        return False
    if int(length) >= int(read_length):
        return False
    return (int(start) % int(read_length)) + int(length) > int(read_length)


def format_ma_tag(read_length: int,
                  nuc_intervals: Sequence[Tuple[int, int]],
                  msp_intervals: Sequence[Tuple[int, int]],
                  tf_intervals: Sequence[Tuple[int, int]] = (),
                  nuc_qual_spec: str = 'Q',
                  tf_qual_spec: str = 'QQQ') -> str:
    """Build the MA:Z string per the fiberseq Molecular-annotation spec.

    Coordinates are converted from 0-based (internal) to 1-based (spec).
    """
    # Strand field is '.' (unknown): nuc/msp/tf are strand-agnostic molecular
    # features, matching fibertools. (Versions <= 2.13.1 wrote '+'; the parser
    # still accepts it.)
    parts = [str(int(read_length))]
    if nuc_intervals:
        nucs = ','.join(f'{int(s) + 1}-{int(end)}' for s, end in nuc_intervals)
        parts.append(f'nuc.{nuc_qual_spec}:{nucs}' if nuc_qual_spec
                     else f'nuc.:{nucs}')
    if msp_intervals:
        msps = ','.join(f'{int(s) + 1}-{int(end)}' for s, end in msp_intervals)
        parts.append(f'msp.:{msps}')
    if tf_intervals:
        tfs = ','.join(f'{int(s) + 1}-{int(end)}' for s, end in tf_intervals)
        parts.append(f'tf.{tf_qual_spec}:{tfs}' if tf_qual_spec
                     else f'tf.:{tfs}')
    return ';'.join(parts)


def format_an_tag(annotation_names: Sequence[Optional[str]]) -> str:
    """Build an AN:Z tag aligned to MA annotation order.

    FiberHMM uses AN to give both clipped pieces of a circularly wrapped
    annotation the same feature ID. Non-wrapped annotations receive unique IDs
    whenever AN is emitted so the tag has one unambiguous name per annotation.
    """
    return ','.join(str(name or '.') for name in annotation_names)


def parse_an_tag(an_string: str) -> List[str]:
    """Parse an AN:Z string into names aligned with MA annotations."""
    if not an_string:
        return []
    return [tok if tok != '.' else '' for tok in an_string.split(',')]


def format_aq_array(nq_values: Sequence[int],
                    tf_q_values: Sequence[int] = (),
                    tf_lq_values: Sequence[int] = (),
                    tf_rq_values: Sequence[int] = (),
                    nuc_lq_values: Sequence[int] = (),
                    nuc_rq_values: Sequence[int] = ()) -> array.array:
    """Build the AQ:B:C array, interleaved per annotation in MA order.

    Layout for the FiberHMM default schema (nuc.Q, msp., tf.QQQ):
      - One byte per nuc:    (nq,)
      - MSPs:                (no bytes)
      - Three bytes per TF:  (tq, el, er)

    When ``nuc_lq_values``/``nuc_rq_values`` are supplied (the nuc recaller's
    nuc+QQQ schema), each nucleosome instead emits three bytes (nq, el, er),
    mirroring the TF layout. The three nuc arrays must then be equal length.
    """
    def clamp(v):
        return max(0, min(255, int(v)))

    out = array.array('B')
    if nuc_lq_values or nuc_rq_values:
        if not (len(nq_values) == len(nuc_lq_values) == len(nuc_rq_values)):
            raise ValueError("nuc quality arrays must have equal length")
        for nq, el, er in zip(nq_values, nuc_lq_values, nuc_rq_values):
            out.append(clamp(nq))
            out.append(clamp(el))
            out.append(clamp(er))
    else:
        for nq in nq_values:
            out.append(clamp(nq))
    if tf_q_values:
        if not (len(tf_q_values) == len(tf_lq_values) == len(tf_rq_values)):
            raise ValueError("TF quality arrays must have equal length")
        for tq, el, er in zip(tf_q_values, tf_lq_values, tf_rq_values):
            out.append(clamp(tq))
            out.append(clamp(el))
            out.append(clamp(er))
    return out


def parse_ma_tag(ma_string: str) -> dict:
    """Parse a MA:Z string into a dict.

    Returns:
        {
            'read_length': int,
            'nuc': [(start_0based, length), ...],
            'msp': [(start_0based, length), ...],
            'tf':  [(start_0based, length), ...],
            'ddda_mcg': [(start_0based, length), ...],
            'raw_types': [(name, strand, qual_spec, [(s,l), ...]), ...],
        }

    Coordinates are 0-based (converted from the 1-based spec format).
    """
    if not ma_string:
        raise ValueError('empty MA tag')
    pieces = ma_string.split(';')
    try:
        read_length = int(pieces[0])
    except ValueError:
        raise ValueError(f'MA tag must start with read length; got {pieces[0]!r}')
    out = {
        'read_length': read_length,
        'nuc': [],
        'msp': [],
        'tf': [],
        DDDA_MCG_FEATURE: [],
        DDDA_UCG_FEATURE: [],
        DDDA_MCG_HEMI_FEATURE: [],
        'raw_types': [],
    }
    for chunk in pieces[1:]:
        if not chunk:
            continue
        if ':' not in chunk:
            raise ValueError(f'MA chunk missing colon: {chunk!r}')
        head, data = chunk.split(':', 1)
        for i, c in enumerate(head):
            if c in '+-.':
                name = head[:i]
                strand = head[i]
                qual_spec = head[i + 1:]
                break
        else:
            raise ValueError(f'MA head missing strand: {head!r}')
        intervals: List[Tuple[int, int]] = []
        for tok in data.split(','):
            if not tok:
                continue
            if '-' not in tok:
                raise ValueError(f'MA interval missing dash: {tok!r}')
            s_str, l_str = tok.split('-', 1)
            intervals.append((int(s_str) - 1, int(l_str)))
        out['raw_types'].append((name, strand, qual_spec, intervals))
        if name in out:
            out[name].extend(intervals)
    return out


# fibertools-rs >= 0.13 writes the same Molecular-annotation spec as FiberHMM's
# MA/AQ/AN under mixed-case names (e.g. ``Ma:Z:3000;nuc.:1239-166,...;msp.:...;
# fire.Q:...`` with ``Aq`` holding one byte per fire.Q element), always in
# molecular frame. FiberHMM's own MA wins when a read carries both.
FIBERTOOLS_ANNOTATION_TAGS = ('Ma', 'Aq', 'An')
FIBERHMM_ANNOTATION_TAGS = ('MA', 'AQ', 'AN')


def has_annotation_tag(read) -> bool:
    """True when ``read`` carries FiberHMM ``MA`` or fibertools ``Ma``."""
    return any(read.has_tag(tags[0]) for tags in
               (FIBERHMM_ANNOTATION_TAGS, FIBERTOOLS_ANNOTATION_TAGS))


def annotation_tags(read):
    """``(ma, aq, an, source)`` of a read's molecular annotations, or ``None``.

    ``source`` is ``'MA'`` for FiberHMM's tags (frame from the header, see
    :mod:`fiberhmm.io.annotation_frame`) or ``'Ma'`` for fibertools' (always
    molecular frame). ``aq``/``an`` are ``None`` when absent.
    """
    for ma_tag, aq_tag, an_tag in (FIBERHMM_ANNOTATION_TAGS, FIBERTOOLS_ANNOTATION_TAGS):
        if read.has_tag(ma_tag):
            return (str(read.get_tag(ma_tag)),
                    read.get_tag(aq_tag) if read.has_tag(aq_tag) else None,
                    read.get_tag(an_tag) if read.has_tag(an_tag) else None,
                    ma_tag)
    return None


def fibertools_ma_intervals(read) -> Optional[dict]:
    """A fibertools ``Ma`` tag's nucleosomes and MSPs, molecular frame.

    Returns ``{'nuc': [(start, length), ...], 'msp': [...]}`` (0-based) when
    the read has ``Ma`` and no FiberHMM ``MA``, else ``None``. Used where
    FiberHMM reads legacy ns/nl/as/al: fibertools >= 0.13 no longer writes those.
    """
    if read.has_tag('MA') or not read.has_tag('Ma'):
        return None
    parsed = parse_ma_tag(str(read.get_tag('Ma')))
    return {'nuc': list(parsed['nuc']), 'msp': list(parsed['msp'])}


def parse_aq_array(aq, qual_spec_per_type: Sequence[str],
                   n_annotations_per_type: Sequence[int]) -> List[List[int]]:
    """Parse the flat AQ array into per-annotation quality lists.

    Walks the AQ bytes consuming ``len(qual_spec)`` bytes per annotation,
    in the same order as the MA string.
    """
    result: List[List[int]] = []
    idx = 0
    aq_values = aq if aq is not None else ()
    if not (hasattr(aq_values, "__len__") and hasattr(aq_values, "__getitem__")):
        aq_values = tuple(aq_values)
    aq_len = len(aq_values)
    for spec, n in zip(qual_spec_per_type, n_annotations_per_type):
        n_q = len(spec)
        for _ in range(n):
            if n_q == 0:
                result.append([])
            else:
                end = min(idx + n_q, aq_len)
                result.append([int(aq_values[i]) for i in range(idx, end)])
                idx += n_q
    return result


CORE_MA_LAYERS = frozenset({'nuc', 'msp', 'tf'})


def replace_read_tags(read, updates) -> None:
    """Set or remove aux tags without moving the others.

    ``updates`` maps tag -> ``(value, value_type)`` (``value_type`` may be None
    for arrays, whose subtype comes from the ``array`` typecode) or ``None`` to
    remove the tag. Unlike repeated ``set_tag`` calls, which move a replaced
    tag to the end of the record, every tag keeps its position, so untouched
    tags stay byte-identical and a replaced tag stays where it was. New tags
    are appended in ``updates`` order.
    """
    out, done = [], set()
    for tag, value, value_type in read.get_tags(with_value_type=True):
        if tag in updates:
            done.add(tag)
            if updates[tag] is None:
                continue
            value, value_type = updates[tag]
        out.append(tag_entry(tag, value, value_type))
    for tag, update in updates.items():
        if tag not in done and update is not None:
            value, value_type = update
            out.append(tag_entry(tag, value, value_type))
    read.set_tags(out)


def tag_entry(tag, value, value_type):
    """One ``set_tags`` entry from a ``get_tags(with_value_type=True)`` triple. pysam reads an unsigned 32-bit value
    at or above 2^31 back as a negative ``I`` (and then refuses to write it): such a value is restored first, so a
    record keeps its tags byte for byte."""
    if value_type == 'I' and isinstance(value, int) and value < 0:
        value += 1 << 32
    return (tag, value) if value_type in (None, 'B') else (tag, value, value_type)


def drop_ma_layers(read, drop) -> int:
    """Remove MA groups whose logical name satisfies ``drop(name)``.

    Their AQ quality bytes and AN names go with them; every other group, byte
    and name is kept in order, and other tags do not move. An MA left with no
    groups is removed together with AQ/AN; AQ is removed when no bytes remain
    and AN when no annotation keeps a name. Returns the number of intervals
    removed. Raises ``ValueError`` on an inconsistent MA/AQ/AN.
    """
    if not read.has_tag('MA'):
        return 0
    ma = str(read.get_tag('MA'))
    types = parse_ma_tag(ma)['raw_types']
    if not any(drop(name) for name, *_ in types):
        return 0
    aq = list(read.get_tag('AQ')) if read.has_tag('AQ') else []
    count = sum(len(iv) for *_, iv in types)
    names = parse_an_tag(str(read.get_tag('AN'))) if read.has_tag('AN') else None
    if len(aq) != sum(len(q) * len(iv) for _, _, q, iv in types) or (names is not None and len(names) != count):
        raise ValueError(f'{read.query_name}: MA/AQ/AN length mismatch')
    sections = [s for s in ma.split(';')[1:] if s]
    kept, quals, kept_names, qi, ni, removed = [ma.split(';')[0]], [], [], 0, 0, 0
    for section, (name, _strand, spec, intervals) in zip(sections, types):
        n, nq = len(intervals), len(intervals) * len(spec)
        if drop(name):
            removed += n
        else:
            kept.append(section)
            quals.extend(aq[qi:qi + nq])
            if names is not None:
                kept_names.extend(names[ni:ni + n])
        qi += nq
        ni += n
    has_groups = len(kept) > 1
    updates = {'MA': (';'.join(kept), 'Z') if has_groups else None}
    if read.has_tag('AQ') or quals:
        updates['AQ'] = (array.array('B', quals), None) if (has_groups and quals) else None
    if names is not None:
        updates['AN'] = (format_an_tag(kept_names), 'Z') if (has_groups and any(kept_names)) else None
    replace_read_tags(read, updates)
    return removed
