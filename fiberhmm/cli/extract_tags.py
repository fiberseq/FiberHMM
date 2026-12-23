#!/usr/bin/env python3
"""
fiberhmm-extract - Extract tags from FiberHMM-tagged BAMs to BED12/bigBed.

Supported annotation types:
  - nucleosome: Nucleosomes (ns/nl or MA nuc) -> BED12 (one line per read).
                ('footprint' is a deprecated alias.)
  - msp: Methylase-sensitive patches (as/al) -> BED12 (one line per read)
  - tf:  TF/Pol II footprints (MA/AQ tf.QQQ) -> BED12 (one line per read).
         Quality filter: --min-tq (default 50 = LLR >= 5 nats,
         matches fiberhmm-recall-tfs's default emission floor).
  - m6a:  m6A modification positions (MM/ML) -> BED12 (one line per read)
  - m5c:  DddA MA ddda_mcg spans, or native MM/ML 5mC positions -> BED12
  - deam: DAF-seq deamination calls from R/Y IUPAC codes in the query
          sequence (written by fiberhmm-daf-encode) -> BED12 (one line per
          read). The DAF analogue of --m6a for IUPAC-encoded BAMs that
          don't carry MM/ML.
  - var: (--variants VCF) the allele each read carries at VCF sites.
  - sv:  (--sv) per-read CIGAR deletions/insertions, long clips, SA tag.
         See fiberhmm.io.read_layers.

Extracts various tag types from tagged BAM files using region-parallel processing:
  - nucleosome: Nucleosomes (ns/nl tags) -> BED12 (one line per read)
  - msp: Methylase-sensitive patches (as/al tags) -> BED12 (one line per read)
  - m6a: m6A modification positions (from MM/ML tags) -> BED12 (one line per read)
  - m5c: DddA MA ddda_mcg spans or native MM/ML 5mC -> BED12 (one line per read)

Output files are named: {dataset}_{type}.bb (bigBed by default)

Usage:
    # Default: extract all types to bigBed in same directory as input
    fiberhmm-extract -i tagged.bam

    # Extract only nucleosomes
    fiberhmm-extract -i tagged.bam --nucleosome

    # Extract to specific directory with 8 cores
    fiberhmm-extract -i tagged.bam -o output/ -c 8

    # Keep BED files (in addition to bigBed)
    fiberhmm-extract -i tagged.bam --keep-bed
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from numbers import Integral
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pysam

from fiberhmm import defaults as D
from fiberhmm.core.bam_reader import cigar_to_query_ref
from fiberhmm.core.progress import progress, progress_end
from fiberhmm.inference.bam_output import atomic_output, temporary_output_path
from fiberhmm.inference.parallel import _get_genome_regions
from fiberhmm.inference.region_planning import RegionPlanError
from fiberhmm.io.legacy_tags import array_tag_pair, has_array_tag_pair, int_array
from fiberhmm.io.ma_tags import (
    DDDA_MCG_FEATURE,
    annotation_tags,
    flip_interval_frame,
    flip_intervals_to_seq,
    parse_an_tag,
    parse_aq_array,
    parse_ma_tag,
)


def get_chrom_sizes(bam_path: str) -> Dict[str, int]:
    """Extract chromosome sizes from BAM header."""
    if not os.path.exists(bam_path):
        raise FileNotFoundError(f"BAM file not found: {bam_path}")
    if os.path.getsize(bam_path) == 0:
        raise ValueError(
            f"BAM file is empty: {bam_path}\n"
            f"  This usually means the upstream tool (e.g. fiberhmm-call) "
            f"failed mid-stream. Re-run with -c 1 to surface the underlying error."
        )
    try:
        with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
            return {sq['SN']: sq['LN'] for sq in bam.header['SQ']}
    except ValueError as e:
        raise ValueError(
            f"Could not read BAM {bam_path}: {e}\n"
            f"  The file may be truncated or header-only. If it was produced "
            f"by fiberhmm-call, that run likely failed mid-stream — re-run "
            f"with -c 1 to surface the underlying error."
        ) from e


# Global worker state
_worker_params = None

def _init_extract_worker(params: dict):
    """Initialize worker with parameters."""
    global _worker_params
    _worker_params = params


def _build_query_to_ref(read):
    """Build query->reference position lookup from CIGAR (numpy int64 array).

    Returns a numpy int64 array indexed by query position.  ``-1`` means
    the query position has no reference mapping (insertion, soft-clip,
    or out-of-range).  Computed once per read and shared across all
    extraction types.

    Use ``_q2r_lookup(arr, qpos)`` to do bounds-checked lookup returning
    None for unmapped positions (drop-in for the old dict.get()).

    ~10× faster than get_aligned_pairs() + dict construction on long reads:
    avoids the 20k+ Python tuple allocations pysam emits per read.
    """
    return cigar_to_query_ref(read)


def _q2r_lookup(query_to_ref, qpos):
    """Dict.get()-compatible lookup on the numpy array returned by
    _build_query_to_ref.  Returns None for unmapped / out-of-range."""
    if 0 <= qpos < len(query_to_ref):
        r = int(query_to_ref[qpos])
        return r if r >= 0 else None
    return None


def _bed12_row(ref_name, chrom_start, chrom_end, read_id, score, strand,
               blocks, extra_columns=()):
    block_count = len(blocks)
    block_sizes = ','.join(str(e - s) for s, e, *_ in blocks)
    block_starts = ','.join(str(s - chrom_start) for s, *_ in blocks)
    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if extra_columns:
        row += "\t" + "\t".join(str(c) for c in extra_columns)
    return row


MISSING_HAPLOTYPE_VALUE = -1
HAPLOTYPE_INT_MIN = -(2 ** 31)
HAPLOTYPE_INT_MAX = 2 ** 31 - 1


def _haplotype_columns(read, enabled: bool):
    """Return scalar ``HP``/``PS`` values for an optional BED suffix.

    ``HP`` is defined on phased records as a positive haplotype number and
    ``PS`` as a non-negative phase-set identifier.  ``-1`` is therefore an
    unambiguous missing sentinel for either field.  Non-integer tag payloads
    are treated as missing rather than making an extraction worker fail.
    """
    if not enabled:
        return ()

    values = []
    for tag in ('HP', 'PS'):
        try:
            raw_value = read.get_tag(tag)
        except KeyError:
            values.append(MISSING_HAPLOTYPE_VALUE)
            continue

        # autoSQL ``int`` is signed 32-bit.  Require an actual integral BAM
        # payload instead of silently truncating floats or parsing strings.
        # ``bool`` is an Integral subclass in Python but is not a valid HP/PS
        # payload.
        if isinstance(raw_value, bool) or not isinstance(raw_value, Integral):
            values.append(MISSING_HAPLOTYPE_VALUE)
            continue
        value = int(raw_value)
        if not HAPLOTYPE_INT_MIN <= value <= HAPLOTYPE_INT_MAX:
            values.append(MISSING_HAPLOTYPE_VALUE)
            continue
        values.append(value)
    return tuple(values)


def _duplicate_bed_value(read) -> int:
    """Return the BED-safe representation of BAM duplicate flag 0x400."""
    return int(bool(getattr(read, 'is_duplicate', False)))


def _footprint_annotation_tags(read):
    """``annotation_tags`` restricted to an MA/Ma tag holding footprint (nuc/msp/tf) groups.

    An MA carrying only other groups (``ddda_mcg.``, ``fire.Q``) does not call
    the read's footprints: fibertools' ``Ma`` (when it has footprint groups) or
    the legacy ns/nl/as/al tags do. ``None`` when neither tag has footprint groups."""
    from fiberhmm.io.legacy_tags import ma_has_footprint_groups
    from fiberhmm.io.ma_tags import FIBERHMM_ANNOTATION_TAGS, FIBERTOOLS_ANNOTATION_TAGS

    for ma_tag, aq_tag, an_tag in (FIBERHMM_ANNOTATION_TAGS, FIBERTOOLS_ANNOTATION_TAGS):
        if read.has_tag(ma_tag) and ma_has_footprint_groups(read.get_tag(ma_tag)):
            return (str(read.get_tag(ma_tag)),
                    read.get_tag(aq_tag) if read.has_tag(aq_tag) else None,
                    read.get_tag(an_tag) if read.has_tag(an_tag) else None,
                    ma_tag)
    return None


def _parse_all_ma_annotations(read, *, annotation_frame='molecular', molecular_layers=frozenset(),
                              dot_groups_molecular=False, group_frame=None, footprints_only=False):
    """Parse MA/AQ/AN once and return annotations grouped by type.

    Values retain the exact target-specific ordering and quality orientation
    previously returned by :func:`_parse_ma_annotations`. Without FiberHMM's
    ``MA`` the fibertools (>= 0.13) ``Ma``/``Aq``/``An`` tags are read instead;
    those are always molecular frame, whatever ``annotation_frame`` says.
    Groups named in ``molecular_layers`` (consensus family layers, declared
    molecular by their FIBERHMM-CONSENSUS-MA contract) are molecular too, and
    with ``dot_groups_molecular`` (a header without frame evidence) so is
    every '.'-strand group (``annotation_frame.ma_group_is_molecular``).
    ``group_frame`` (``annotation_frame.MAGroupFrame``) decides each group
    instead of the three options above. With ``footprints_only`` the tag read
    is the first one holding nuc/msp/tf groups (:func:`_footprint_annotation_tags`).
    """
    if annotation_frame not in ('seq', 'molecular'):
        raise ValueError('Unknown MA annotation frame')
    tags = _footprint_annotation_tags(read) if footprints_only else annotation_tags(read)
    if tags is None:
        return None
    ma_str, aq, an, source = tags
    if source == 'Ma':
        annotation_frame = 'molecular'
    if aq is None:
        aq = []
    try:
        an_names = parse_an_tag(str(an)) if an is not None else []
    except (TypeError, ValueError):
        an_names = []
    try:
        parsed = parse_ma_tag(ma_str)
    except ValueError:
        return None

    qual_specs = [rt[2] for rt in parsed['raw_types']]
    n_per_type = [len(rt[3]) for rt in parsed['raw_types']]
    per_annotation = parse_aq_array(aq, qual_specs, n_per_type)

    annotations = {}
    ann_idx = 0
    read_length = int(parsed['read_length'])
    read_reverse = bool(getattr(read, 'is_reverse', False))
    for name, strand, _qspec, intervals in parsed['raw_types']:
        if group_frame is not None and annotation_frame != 'molecular':
            molecular = group_frame.is_molecular(name, strand)
        else:
            molecular = (annotation_frame == 'molecular' or name in molecular_layers
                         or (dot_groups_molecular and strand == '.'))
        is_reverse = read_reverse and molecular
        for s, length in intervals:
            quals = per_annotation[ann_idx] if ann_idx < len(per_annotation) else []
            ann_name = an_names[ann_idx] if ann_idx < len(an_names) else ''
            # MA is molecular frame; flip to SEQ (query) for ref mapping.
            a_start, a_len = (flip_interval_frame(int(s), int(length), read_length)
                              if is_reverse else (int(s), int(length)))
            q_out = [int(q) for q in quals]
            # The BED is genomic, so emit QQQ edge bytes in GENOMIC left/right
            # order: on a reverse read the molecular 5' edge (el) is the
            # genomic-right edge, so swap el<->er. (q[0] = nq/tq is unchanged.)
            if is_reverse and len(q_out) >= 3:
                q_out[1], q_out[2] = q_out[2], q_out[1]
            annotations.setdefault(name, []).append({
                'start': a_start,
                'length': a_len,
                'quals': q_out,
                'name': ann_name,
                'read_length': read_length,
            })
            ann_idx += 1
    return annotations


def resolve_extract_frames(header, input_frame: str = 'auto') -> dict:
    """Coordinate frames of a BAM's footprint tags, by the rule the rest of
    FiberHMM reads them with (``fiberhmm.io.annotation_frame``;
    docs/reference/footprint-tag-frame.md).

    ``MA`` follows the header (SEQ unless ``coord=molecular`` is declared;
    consensus family layers molecular; without any frame evidence, '.'
    groups molecular). Legacy ``ns/nl/as/al`` follow the @PG provenance, or
    ``input_frame`` (``molecular``/``query``) when given; ``legacy`` is
    ``None`` when merged histories disagree. Picklable, for the workers.
    """
    from fiberhmm.io.annotation_frame import LegacyFrame, MAGroupFrame
    if input_frame not in _INPUT_FRAMES:
        raise ValueError(f'input_frame must be one of {", ".join(_INPUT_FRAMES)}')
    legacy = LegacyFrame(header, _INPUT_FRAMES[input_frame])
    groups = MAGroupFrame(header)   # shared with the duplex recall mask
    return {
        'ma_groups': groups,
        'ma': groups.header_frame,
        'ma_dot_molecular': not groups.evidence,
        # Consensus family layers and m5C groups (always molecular).
        'molecular_layers': groups.molecular_layers,
        'legacy': legacy.frame,
        'legacy_reason': legacy.reason,
        'legacy_dot_molecular': legacy.assumed,
        'legacy_warning': legacy.warning('fiberhmm-extract'),
    }


_INPUT_FRAMES = {'auto': None, 'molecular': True, 'query': False}


def _ma_parse_options(frames) -> dict:
    """Keyword options of :func:`_parse_all_ma_annotations` for ``frames``
    (``None``: every MA group molecular, the reading of direct callers)."""
    if frames is None:
        return {}
    return {'annotation_frame': frames['ma'], 'group_frame': frames['ma_groups']}


def _legacy_tags_to_seq(starts, lengths, read, frames):
    """Legacy ``ns/nl`` (or ``as/al``) in SEQ frame: flipped when this read's
    tags are molecular (always, for ``frames=None``)."""
    if frames is not None:
        from fiberhmm.io.annotation_frame import MOLECULAR, read_has_dot_footprint_group
        frame = frames['legacy']
        if frames['legacy_dot_molecular'] and read_has_dot_footprint_group(read):
            frame = MOLECULAR
        if frame is None:
            raise ValueError(f"cannot tell the frame of read {read.query_name}'s "
                             f"ns/nl/as/al: {frames['legacy_reason']}")
        if frame != MOLECULAR:
            return [int(x) for x in starts], [int(x) for x in lengths]
    return flip_intervals_to_seq(starts, lengths, read)


def _parse_ma_annotations(read, target_name: str, frames=None):
    """Return target annotations from MA/AQ/AN in positional annotation order.

    For a footprint target (nuc/msp/tf) only an MA/Ma tag holding footprint
    groups is authoritative; ``None`` (fall back to legacy tags) otherwise."""
    from fiberhmm.io.legacy_tags import FOOTPRINT_GROUP_TYPES

    parsed = _parse_all_ma_annotations(read, **_ma_parse_options(frames),
                                       footprints_only=target_name in FOOTPRINT_GROUP_TYPES)
    if parsed is None:
        return None
    return parsed.get(target_name, [])


def _annotate_circular_parts(annotations, read_length: int):
    """Add circular grouping metadata to parsed MA annotation dicts."""
    grouped = {}
    for idx, ann in enumerate(annotations):
        name = ann.get('name') or ''
        key = name if name else f'__single_{idx}'
        grouped.setdefault(key, []).append(ann)

    for idx, ann in enumerate(annotations):
        name = ann.get('name') or ''
        group = grouped[name] if name and name in grouped else [ann]
        pieces = sorted(group, key=lambda a: (a['start'] != 0, a['start']))
        touches_left = [p for p in pieces if int(p['start']) == 0]
        touches_right = [
            p for p in pieces
            if int(p['start']) + int(p['length']) == int(read_length)
        ]
        is_wrapped_group = (
            bool(name) and len(pieces) > 1
            and len(touches_left) == 1 and len(touches_right) == 1
        )
        circ_parts = len(pieces) if is_wrapped_group else 1
        circ_part = (
            next((i for i, piece in enumerate(pieces, start=1) if piece is ann), 1)
            if is_wrapped_group else 1
        )
        mol_start = ann['start']
        mol_length = ann['length']
        circ_id = '.'
        if is_wrapped_group:
            circ_id = name
            end_piece = max(pieces, key=lambda a: a['start'])
            mol_start = end_piece['start']
            mol_length = min(read_length, sum(p['length'] for p in pieces))
        ann['circ_id'] = circ_id
        ann['circ_part'] = circ_part
        ann['circ_parts'] = circ_parts
        ann['mol_start'] = mol_start
        ann['mol_length'] = mol_length
    return annotations


def _query_span_to_ref_blocks(query_to_ref, qstart, qend):
    """Contiguous reference blocks ``[(start, end), ...]`` covered by ``[qstart, qend)``.

    Each returned ``(start, end)`` is a half-open, contiguous reference run
    of aligned bases inside ``[qstart, qend)``.  Unaligned query positions
    (soft-clips ``S``, insertions ``I``) are skipped without splitting the
    block because aligned bases flanking an insertion remain contiguous on
    the reference (``ref[i+1] == ref[i] + 1``).  Reference deletions/skips
    (CIGAR ``D``/``N``) advance the reference coordinate by more than 1
    (``ref[i+1] > ref[i] + 1``) and split the span into separate reference
    blocks so deleted reference sequence is never absorbed into BED
    ``blockSizes``.

    Returns an empty list when no base inside ``[qstart, qend)`` is aligned.
    """
    lo = max(0, int(qstart))
    hi = min(len(query_to_ref), int(qend))
    if hi <= lo:
        return []
    span = np.asarray(query_to_ref[lo:hi])
    refs = span[span >= 0]
    if refs.size == 0:
        return []
    if refs.size == 1:
        r = int(refs[0])
        return [(r, r + 1)]
    if refs[0] > refs[-1]:
        refs = refs[::-1]
    breaks = np.flatnonzero(np.diff(refs) != 1)
    if breaks.size == 0:
        return [(int(refs[0]), int(refs[-1]) + 1)]
    starts = np.empty(breaks.size + 1, dtype=np.intp)
    ends = np.empty(breaks.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = breaks + 1
    ends[:-1] = breaks
    ends[-1] = refs.size - 1
    return [(int(refs[s]), int(refs[e]) + 1) for s, e in zip(starts, ends)]


def _query_span_to_ref_block(query_to_ref, qstart, qend):
    """Outer reference block ``[start, end)`` covered by query span ``[qstart, qend)``.

    The block runs from the first aligned base at or after ``qstart`` to the
    last aligned base before ``qend``, so an interval whose first or last
    base is soft-clipped or inserted keeps its aligned part instead of being
    dropped. Returns None only when no base inside the span is aligned.

    BED12 extraction uses :func:`_query_span_to_ref_blocks` so CIGAR ``D``/``N``
    gaps split into separate blocks instead of inflating block lengths.
    """
    blocks = _query_span_to_ref_blocks(query_to_ref, qstart, qend)
    if not blocks:
        return None
    return blocks[0][0], blocks[-1][1]


def _annotation_to_ref_blocks(ann, query_to_ref):
    qstart = int(ann['start'])
    qend = qstart + int(ann['length'])
    return _query_span_to_ref_blocks(query_to_ref, qstart, qend)


def _annotation_to_ref_block(ann, query_to_ref):
    qstart = int(ann['start'])
    qend = qstart + int(ann['length'])
    return _query_span_to_ref_block(query_to_ref, qstart, qend)


def _extract_ma_interval_type(
    read,
    bed_out,
    target_name: str,
    with_scores: bool,
    query_to_ref,
    block_scores: bool,
    circular_groups: bool,
    min_tq: int = 0,
    haplotype_fields: bool = False,
    frames=None,
) -> Optional[int]:
    annotations = _parse_ma_annotations(read, target_name, frames)
    if annotations is None:
        return None
    if not annotations:
        return 0

    read_length = max((a.get('read_length', 0) for a in annotations), default=0)
    annotations = _annotate_circular_parts(annotations, read_length)

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    blocks = []
    ann_entries = []
    for ann in annotations:
        quals = ann['quals']
        if target_name == 'tf':
            tq = int(quals[0]) if len(quals) >= 1 else 0
            if tq < min_tq:
                continue
        ref_blocks = _annotation_to_ref_blocks(ann, query_to_ref)
        if not ref_blocks:
            continue
        if target_name == 'tf':
            qvals = (
                int(quals[0]) if len(quals) >= 1 else 0,
                int(quals[1]) if len(quals) >= 2 else 0,
                int(quals[2]) if len(quals) >= 3 else 0,
            )
            score = qvals[0]
        elif target_name == 'nuc':
            # nuc.Q (legacy) -> (nq, 0, 0); nuc.QQQ -> (nq, el, er).
            qvals = (
                int(quals[0]) if len(quals) >= 1 else 0,
                int(quals[1]) if len(quals) >= 2 else 0,
                int(quals[2]) if len(quals) >= 3 else 0,
            )
            score = qvals[0]
        else:
            qvals = (0,)
            score = 0
        if circular_groups:
            ann_entries.append((ref_blocks, score, qvals, ann))
        else:
            for ref_start, ref_end in ref_blocks:
                blocks.append((ref_start, ref_end, score, qvals, ann))

    if circular_groups:
        if not ann_entries:
            return 0
        ann_entries.sort(key=lambda x: (x[0][0][0], x[0][-1][1]))
        for ref_blocks, score, qvals, ann in ann_entries:
            chrom_start = ref_blocks[0][0]
            chrom_end = max(e for _, e in ref_blocks)
            extra = []
            if block_scores:
                extra.extend(
                    ','.join(str(v) for _ in ref_blocks) for v in qvals
                )
            extra.extend([
                ann['circ_id'],
                ann['circ_part'],
                ann['circ_parts'],
                ann['mol_start'],
                ann['mol_length'],
            ])
            extra.extend(_haplotype_columns(read, haplotype_fields))
            extra.append(_duplicate_bed_value(read))
            name = read_id
            if ann['circ_id'] != '.':
                name = f"{read_id}|{target_name}|{ann['circ_id']}|{ann['circ_part']}/{ann['circ_parts']}"
            row = _bed12_row(
                ref_name, chrom_start, chrom_end, name,
                score if with_scores else 0,
                strand,
                ref_blocks,
                extra,
            )
            bed_out.write(row + "\n")
        return sum(len(ref_blocks) for ref_blocks, *_ in ann_entries)

    if not blocks:
        return 0

    blocks.sort(key=lambda x: (x[0], x[1]))
    chrom_start = blocks[0][0]
    chrom_end = max(b[1] for b in blocks)
    mean_score = int(sum(b[2] for b in blocks) / len(blocks)) if with_scores else 0
    extra = []
    if block_scores:
        if target_name in ('tf', 'nuc'):
            # tf.QQQ / nuc.QQQ: three per-block quality columns
            extra.extend([
                ','.join(str(b[3][0]) for b in blocks),
                ','.join(str(b[3][1]) for b in blocks),
                ','.join(str(b[3][2]) for b in blocks),
            ])
        else:
            extra.append(','.join(str(b[3][0]) for b in blocks))
    extra.extend(_haplotype_columns(read, haplotype_fields))
    extra.append(_duplicate_bed_value(read))
    row = _bed12_row(
        ref_name,
        chrom_start,
        chrom_end,
        read_id,
        mean_score,
        strand,
        [(b[0], b[1]) for b in blocks],
        extra,
    )
    bed_out.write(row + "\n")
    return len(blocks)


def _earliest_overlapping_start(input_bam: str, index_filename, chrom: str,
                                pos: int) -> int:
    """Smallest reference_start among alignments covering ``pos`` (else pos)."""
    best = pos
    with pysam.AlignmentFile(input_bam, "rb", check_sq=False,
                             index_filename=index_filename) as bam:
        try:
            for read in bam.fetch(chrom, pos, pos + 1):
                if read.reference_start < best:
                    best = read.reference_start
        except ValueError:
            pass
    return best


def parse_region_arg(text: str, contig_lengths: Dict[str, int]) -> Tuple[str, int, int]:
    """``CHROM`` or ``CHROM:START-END`` (1-based inclusive, samtools style;
    commas allowed) -> 0-based half-open ``(chrom, start, end)``."""
    text = text.strip()
    if text in contig_lengths:
        return text, 0, contig_lengths[text]
    chrom, sep, span = text.rpartition(':')
    if not sep or chrom not in contig_lengths:
        raise ValueError(f"--region {text!r}: contig not in the BAM header")
    span = span.replace(',', '')
    try:
        a, _dash, b = span.partition('-')
        start = int(a) - 1
        end = int(b) if b else contig_lengths[chrom]
    except ValueError:
        raise ValueError(f"--region {text!r}: expected CHROM:START-END") from None
    start = max(0, start)
    end = min(end, contig_lengths[chrom])
    if end <= start:
        raise ValueError(f"--region {text!r}: empty interval")
    return chrom, start, end


def read_regions_bed(path: str, contig_lengths: Dict[str, int]) -> list:
    """``(chrom, start, end)`` from a BED (0-based); header/comment lines skipped."""
    out = []
    with open(path) as handle:
        for n, line in enumerate(handle, 1):
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            fields = line.rstrip('\n').split('\t')
            if len(fields) < 3:
                raise ValueError(f"{path}:{n}: a BED line needs chrom, start, end")
            chrom = fields[0]
            if chrom not in contig_lengths:
                raise ValueError(f"{path}:{n}: contig {chrom!r} not in the BAM header")
            start, end = int(fields[1]), min(int(fields[2]), contig_lengths[chrom])
            if end > start:
                out.append((chrom, max(0, start), end))
    if not out:
        raise ValueError(f"{path}: no intervals")
    return out


def plan_extract_regions(input_bam: str, region_size: int, skip_scaffolds: bool,
                         chroms, windows=None):
    """``(regions, left_open)`` for the region workers.

    Without ``windows`` this is the whole-genome plan (each read is written by
    the region its alignment starts in). With windows (``--region`` /
    ``--regions-bed``) the merged windows on selected contigs are split into
    ``region_size`` pieces; the first piece of each window also takes the
    reads that start before the window but not before the end of the
    previous window (``left_open[(chrom, start)]``, -1 for the first), so
    every alignment overlapping the windows is written once, by the first
    window it overlaps.
    """
    if int(region_size) <= 0:
        raise RegionPlanError("--region-size must be a positive number of bp")
    if windows is None:
        return _get_genome_regions(input_bam, region_size, skip_scaffolds, chroms), {}
    from fiberhmm.inference.region_planning import _selected
    from fiberhmm.io.variant_discovery import merge_windows
    with pysam.AlignmentFile(input_bam, 'rb', check_sq=False) as bam:
        order = list(bam.references)
    merged = [w for w in merge_windows(windows, order)
              if _selected(w[0], skip_scaffolds, chroms)]
    if not merged:
        raise RegionPlanError("no genomic regions to process: --region/--regions-bed "
                              "left nothing on the selected contigs")
    regions, left_open = [], {}
    prev_end = {}
    for chrom, s, e in merged:
        # A read starting before this window belongs here only when it does
        # not overlap the previous window on the contig (it is written
        # there), so a read spanning two windows is written once.
        left_open[(chrom, s)] = prev_end.get(chrom, -1)
        prev_end[chrom] = e
        for a in range(s, e, int(region_size)):
            regions.append((chrom, a, min(e, a + int(region_size))))
    return regions, left_open


def resolve_discovered_variants(input_bam: str, discovery=None, *, regions=None,
                                chroms=None, skip_scaffolds: bool = False,
                                out_dir: Optional[str] = None, log=print):
    """Run (or reuse) variant discovery and return ``(VariantOptions,
    DiscoveryResult)`` for the ``var`` layer.

    The discovered VCF is placed in ``out_dir`` (copied there when the cache
    is elsewhere) so a viewer finds it next to the var bigBed. Discovery
    covers ``regions`` when given, else every contig ``chroms`` /
    ``skip_scaffolds`` select.
    """
    from fiberhmm.io.read_layers import VariantOptions, bam_looks_daf
    from fiberhmm.io.variant_discovery import (
        DiscoveryOptions, discover_variants, place_beside,
    )
    from fiberhmm.inference.region_planning import _selected
    discovery = discovery or DiscoveryOptions()
    out_dir = out_dir or os.path.dirname(os.path.abspath(input_bam))
    with pysam.AlignmentFile(input_bam, 'rb', check_sq=False) as bam:
        contigs = list(zip(bam.references, bam.lengths))
    if regions is not None:
        windows = [w for w in regions if _selected(w[0], skip_scaffolds, chroms)]
    else:
        windows = [(c, 0, n) for c, n in contigs if _selected(c, skip_scaffolds, chroms)]
    result = discover_variants(input_bam, discovery, windows=windows,
                               default_cache_dir=out_dir, log=log)
    os.makedirs(out_dir, exist_ok=True)
    path = place_beside(result.vcf, out_dir)
    options = VariantOptions(path=path, source_path=path,
                             bam_is_daf=bam_looks_daf(input_bam))
    return options, result


def _extract_region_worker(args) -> Tuple[dict, int, dict]:
    """Multi-type region worker.

    Iterates through reads in one region, computes the query->ref mapping
    ONCE per read, and dispatches to every requested extractor using the
    cached mapping.  Each extractor writes to its own per-type temp BED.

    This is 2-5× faster than the old single-type worker when multiple
    types are requested (which is the default) because:
      - BAM iteration happens once instead of N times
      - aligned_pairs is computed once per read instead of N times
      - ProcessPool startup cost is paid once instead of N times

    Args: (region, input_bam, {extract_type: temp_bed_path})
    Returns: ({extract_type: temp_bed_path}, n_reads, {extract_type: n_features})
    """
    global _worker_params

    try:
        (chrom, start, end), input_bam, temp_bed_paths = args
        start = int(start)
        end = int(end)

        params = _worker_params
        extract_types = params['extract_types']
        min_tq = int(params.get('min_tq', 50))
        min_mapq = params['min_mapq']
        prob_threshold = params['prob_threshold']
        with_scores = params['with_scores']
        block_scores = bool(params.get('block_scores', False))
        circular_groups = bool(params.get('circular_groups', False))
        haplotype_fields = bool(params.get('haplotype_fields', False))
        frames = params.get('frames')
        variant_options = params.get('variants')
        sv_min_len = int(params.get('sv_min_len', 30))
        sv_min_clip = int(params.get('sv_min_clip', 100))
        # The first region of a --region window also takes the reads that
        # start before it (they overlap the window).
        left_open_from = (params.get('left_open') or {}).get((chrom, start))
        left_open = left_open_from is not None
        want_sv = 'sv' in extract_types
        want_var = 'var' in extract_types and variant_options is not None
        site_window = None

        n_reads = 0
        n_features = {t: 0 for t in extract_types}
        n_features["chimeras_skipped"] = 0

        pysam.set_verbosity(0)

        with ExitStack() as stack:
            bed_outs = {
                t: stack.enter_context(open(temp_bed_paths[t], 'w')) for t in extract_types
            }
            if want_var:
                from fiberhmm.io.read_layers import SiteWindow
                vcf = stack.enter_context(pysam.VariantFile(variant_options.path))
                origin = start
                if left_open:
                    # Reads starting before the window: sites from the
                    # earliest start among the reads over its first base.
                    origin = _earliest_overlapping_start(
                        input_bam, params.get('index_filename'), chrom, start)
                site_window = SiteWindow(vcf, chrom, variant_options, origin)
            with pysam.AlignmentFile(
                    input_bam, "rb", check_sq=False,
                    index_filename=params.get('index_filename')) as inbam:
                try:
                    read_iter = inbam.fetch(chrom, start, end)
                except ValueError:
                    return (temp_bed_paths, 0, n_features)

                # Which extract types need aligned_pairs?  All of them except
                # pure tag-presence checks — nucleosome, msp, tf, m6a, m5c, deam
                # all need query->ref mapping.
                need_mapping = any(t in extract_types for t in
                                   ('nucleosome', 'msp', 'tf', 'm6a', 'm5c', 'deam',
                                    'bothstrand'))

                for read in read_iter:
                    if read.is_unmapped or read.is_secondary:
                        continue
                    # Supplementary records feed only the sv layer.
                    if read.is_supplementary and not want_sv:
                        continue
                    if read.reference_start >= end:
                        continue
                    if read.reference_start < start and (
                            not left_open or read.reference_start < left_open_from):
                        continue
                    if read.mapping_quality < min_mapq:
                        continue

                    from fiberhmm.inference.chimeras import is_marked_chimera
                    if is_marked_chimera(read):
                        if not read.is_supplementary:
                            n_features['chimeras_skipped'] += 1
                        continue
                    if want_sv:
                        n_features['sv'] += _extract_sv(
                            read, bed_outs['sv'], sv_min_len, sv_min_clip,
                            haplotype_fields=haplotype_fields)
                    if read.is_supplementary:
                        continue
                    n_reads += 1
                    if want_var:
                        n_features['var'] += _extract_var(
                            read, bed_outs['var'], site_window, variant_options,
                            haplotype_fields=haplotype_fields)

                    # Build query->ref mapping once, pass to all extractors.
                    # Lazy: only build if at least one selected type needs it
                    # AND the read has any relevant tags (skip for reads with
                    # no annotations at all).
                    query_to_ref = None

                    if 'nucleosome' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['nucleosome'] += _extract_footprints(
                            read, bed_outs['nucleosome'], with_scores, query_to_ref,
                            block_scores=block_scores,
                            circular_groups=circular_groups,
                            haplotype_fields=haplotype_fields,
                            frames=frames)
                    if 'msp' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['msp'] += _extract_msps(
                            read, bed_outs['msp'], with_scores, query_to_ref,
                            block_scores=block_scores,
                            circular_groups=circular_groups,
                            haplotype_fields=haplotype_fields,
                            frames=frames)
                    if 'tf' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['tf'] += _extract_tfs(
                            read, bed_outs['tf'], with_scores, min_tq, query_to_ref,
                            block_scores=block_scores,
                            circular_groups=circular_groups,
                            haplotype_fields=haplotype_fields,
                            frames=frames)
                    if 'm6a' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['m6a'] += _extract_m6a(
                            read, bed_outs['m6a'], prob_threshold, query_to_ref,
                            block_scores=block_scores,
                            haplotype_fields=haplotype_fields)
                    if 'm5c' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['m5c'] += _extract_m5c(
                            read, bed_outs['m5c'], prob_threshold, query_to_ref,
                            block_scores=block_scores,
                            circular_groups=circular_groups,
                            haplotype_fields=haplotype_fields,
                            frames=frames)
                    if 'deam' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['deam'] += _extract_deam(
                            read, bed_outs['deam'], query_to_ref,
                            block_scores=block_scores,
                            prob_threshold=prob_threshold,
                            haplotype_fields=haplotype_fields)
                    if 'bothstrand' in extract_types:
                        if query_to_ref is None:
                            query_to_ref = _build_query_to_ref(read)
                        n_features['bothstrand'] += _extract_both_strand(
                            read, bed_outs['bothstrand'], query_to_ref,
                            haplotype_fields=haplotype_fields,
                            frames=frames)

        return (temp_bed_paths, n_reads, n_features)

    except Exception as e:
        import sys
        import traceback
        # Surface the actual traceback to stderr (multiprocessing can otherwise
        # swallow worker-side errors — was invisible during the v2.10.4 debug).
        sys.stderr.write(
            f"\n=== WORKER EXCEPTION ({locals().get('chrom','?')}:"
            f"{locals().get('start','?')}-{locals().get('end','?')}, "
            f"n_reads={locals().get('n_reads',0)}): {type(e).__name__}: {e}\n"
            f"{traceback.format_exc()}\n"
        )
        sys.stderr.flush()
        # Re-raise: the region's temp BED is incomplete, and returning it with
        # zero counts used to publish a partial BED with exit 0.
        raise


def _extract_footprints(read, bed_out, with_scores: bool,
                        query_to_ref: Optional[dict] = None,
                        block_scores: bool = False,
                        circular_groups: bool = False,
                        haplotype_fields: bool = False,
                        frames=None) -> int:
    """Extract nucleosome intervals as BED12 (one line per read).

    Prefers the MA ``nuc`` annotation when present; falls back to the legacy
    ns/nl tags only when the read has no MA tag.

    When ``block_scores=True``, appends three columns of comma-separated
    per-block values: blockNq (quality) plus blockEl/blockEr (conservative
    edge sharpness, 0-255). From the recaller's ``nuc.QQQ`` these carry the
    refined edges; for the legacy ns/nl fallback or HMM-only ``nuc.Q``, el/er
    are 0 (edges not refined).
    """
    if query_to_ref is None:
        query_to_ref = _build_query_to_ref(read)
    ma_count = _extract_ma_interval_type(
        read, bed_out, 'nuc', with_scores, query_to_ref,
        block_scores, circular_groups,
        haplotype_fields=haplotype_fields,
        frames=frames,
    )
    if ma_count is not None:
        return ma_count

    # Array-pair rule: ns/nl are calls only as two integer arrays of equal length.
    pair = array_tag_pair(read, 'ns', 'nl')
    if pair is None:
        return 0
    ns_raw, nl_raw = pair
    # SEQ (query) coords for ref mapping: molecular-frame tags are flipped.
    ns, nl = _legacy_tags_to_seq(ns_raw, nl_raw, read, frames)

    if len(ns) == 0:
        return 0

    # Need per-block nq if we're emitting the blockNq column even when
    # with_scores is False (the mean-score column 5 still uses 0).
    scores = None
    if with_scores or block_scores:
        if read.has_tag('nq'):
            scores = int_array(read.get_tag('nq'))   # None for a scalar or string

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    blocks = []  # list of (ref_start, ref_end, score)
    for i, (qstart, length) in enumerate(zip(ns, nl)):
        qend = qstart + length

        ref_blocks = _query_span_to_ref_blocks(query_to_ref, qstart, qend)
        if not ref_blocks:
            continue

        score = 0
        if scores is not None and i < len(scores):
            score = int(scores[i])

        for ref_start, ref_end in ref_blocks:
            blocks.append((ref_start, ref_end, score))

    if not blocks:
        return 0

    blocks.sort(key=lambda x: (x[0], x[1]))

    chrom_start = blocks[0][0]
    chrom_end = max(b[1] for b in blocks)
    block_count = len(blocks)
    block_sizes = ','.join(str(e - s) for s, e, _ in blocks)
    block_starts = ','.join(str(s - chrom_start) for s, _, _ in blocks)

    mean_score = int(sum(sc for _, _, sc in blocks) / len(blocks)) if with_scores else 0

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{mean_score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        # Legacy ns/nl nucs have no edge refinement -> el/er = 0 (unrefined),
        # matching the nucleosome schema's blockNq, blockEl, blockEr columns.
        block_nq = ','.join(str(sc) for _, _, sc in blocks)
        block_zero = ','.join('0' for _ in blocks)
        row += f"\t{block_nq}\t{block_zero}\t{block_zero}"
    if circular_groups:
        row += "\t.\t1\t1\t0\t0"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")

    return len(blocks)


def _extract_tfs(read, bed_out, with_scores: bool, min_tq: int,
                 query_to_ref: Optional[dict] = None,
                 block_scores: bool = False,
                 circular_groups: bool = False,
                 haplotype_fields: bool = False,
                 frames=None) -> int:
    """Extract TF footprints from MA/AQ tags (tf.QQQ annotations) as BED12.

    Reads the spec-compliant MA/AQ tags written by ``fiberhmm-recall-tfs``
    in default (spec) mode. One BED12 row per read with all TF calls as
    blocks; BED score = mean tq across the read's TFs.

    Filters out calls with ``tq < min_tq``. Default ``min_tq = 50`` (LLR
    >= 5 nats) matches ``fiberhmm-recall-tfs``'s default emission floor;
    set to 0 to extract every call, or 100+ for high-confidence only.

    When ``block_scores=True``, appends three columns after blockStarts:
    blockTq, blockEl, blockEr -- the full tf.QQQ quality triplet per call.
    """
    if query_to_ref is None:
        query_to_ref = _build_query_to_ref(read)
    ma_count = _extract_ma_interval_type(
        read, bed_out, 'tf', with_scores, query_to_ref,
        block_scores, circular_groups, min_tq=min_tq,
        haplotype_fields=haplotype_fields,
        frames=frames,
    )
    if ma_count is not None:
        return ma_count

    try:
        ma_str = read.get_tag('MA')
    except KeyError:
        return 0
    try:
        aq = read.get_tag('AQ')
    except KeyError:
        aq = []

    try:
        parsed = parse_ma_tag(ma_str)
    except ValueError:
        return 0

    qual_specs = [rt[2] for rt in parsed['raw_types']]
    n_per_type = [len(rt[3]) for rt in parsed['raw_types']]
    per_annotation = parse_aq_array(aq, qual_specs, n_per_type)

    # Grab full tf.QQQ triplet (tq, el, er) per call.
    tfs_with_quality = []  # (start_0based, length, tq, el, er)
    idx = 0
    for name, _strand, qspec, intervals in parsed['raw_types']:
        for i, (s, length) in enumerate(intervals):
            quals = per_annotation[idx]
            idx += 1
            if name != 'tf':
                continue
            tq = int(quals[0]) if len(quals) >= 1 else 0
            el = int(quals[1]) if len(quals) >= 2 else 0
            er = int(quals[2]) if len(quals) >= 3 else 0
            if tq < min_tq:
                continue
            tfs_with_quality.append((s, length, tq, el, er))

    if not tfs_with_quality:
        return 0

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    blocks = []  # (ref_start, ref_end, tq, el, er)
    for qstart, length, tq, el, er in tfs_with_quality:
        qend = qstart + length
        for ref_start, ref_end in _query_span_to_ref_blocks(query_to_ref, qstart, qend):
            blocks.append((ref_start, ref_end, tq, el, er))

    if not blocks:
        return 0

    blocks.sort(key=lambda x: (x[0], x[1]))

    chrom_start = blocks[0][0]
    chrom_end = max(b[1] for b in blocks)
    block_count = len(blocks)
    block_sizes = ','.join(str(e - s) for s, e, _, _, _ in blocks)
    block_starts = ','.join(str(s - chrom_start) for s, _, _, _, _ in blocks)
    mean_score = int(sum(tq for _, _, tq, _, _ in blocks) / len(blocks)) if with_scores else 0

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{mean_score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        block_tq = ','.join(str(b[2]) for b in blocks)
        block_el = ','.join(str(b[3]) for b in blocks)
        block_er = ','.join(str(b[4]) for b in blocks)
        row += f"\t{block_tq}\t{block_el}\t{block_er}"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")
    return len(blocks)


def _extract_msps(read, bed_out, with_scores: bool,
                  query_to_ref: Optional[dict] = None,
                  block_scores: bool = False,
                  circular_groups: bool = False,
                  haplotype_fields: bool = False,
                  frames=None) -> int:
    """Extract MSP intervals from as/al tags as BED12 (one line per read).

    When ``block_scores=True``, appends a 13th column of comma-separated
    per-block aq values (int[blockCount] blockAq).
    """
    if query_to_ref is None:
        query_to_ref = _build_query_to_ref(read)
    ma_count = _extract_ma_interval_type(
        read, bed_out, 'msp', with_scores, query_to_ref,
        block_scores, circular_groups,
        haplotype_fields=haplotype_fields,
        frames=frames,
    )
    if ma_count is not None:
        return ma_count

    # Array-pair rule: as/al are calls only as two integer arrays of equal length.
    pair = array_tag_pair(read, 'as', 'al')
    if pair is None:
        return 0
    as_raw, al_raw = pair
    as_starts, al_lengths = _legacy_tags_to_seq(as_raw, al_raw, read, frames)

    if len(as_starts) == 0:
        return 0

    scores = None
    if with_scores or block_scores:
        if read.has_tag('aq'):
            scores = int_array(read.get_tag('aq'))   # None for a scalar or string

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    blocks = []  # list of (ref_start, ref_end, score)
    for i, (qstart, length) in enumerate(zip(as_starts, al_lengths)):
        qend = qstart + length

        ref_blocks = _query_span_to_ref_blocks(query_to_ref, qstart, qend)
        if not ref_blocks:
            continue

        score = 0
        if scores is not None and i < len(scores):
            score = int(scores[i])

        for ref_start, ref_end in ref_blocks:
            blocks.append((ref_start, ref_end, score))

    if not blocks:
        return 0

    blocks.sort(key=lambda x: (x[0], x[1]))

    chrom_start = blocks[0][0]
    chrom_end = max(b[1] for b in blocks)
    block_count = len(blocks)
    block_sizes = ','.join(str(e - s) for s, e, _ in blocks)
    block_starts = ','.join(str(s - chrom_start) for s, _, _ in blocks)

    mean_score = int(sum(sc for _, _, sc in blocks) / len(blocks)) if with_scores else 0

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{mean_score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        block_aq = ','.join(str(sc) for _, _, sc in blocks)
        row += f"\t{block_aq}"
    if circular_groups:
        row += "\t.\t1\t1\t0\t0"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")

    return len(blocks)


def _parse_mod_positions_safe(read, target_mod_codes):
    """Safe replacement for pysam's ``read.modified_bases``.

    pysam's ``modified_bases`` segfaults on certain reads (e.g. vg-surjected
    fiber-seq reads with unusual MM/ML layouts) -- see Christy LaFlamme's
    v2.10.4 crash report. We already have a bulletproof numpy parser that
    v2.9.0 adopted for apply/call, so use the same here.

    Returns a list of (query_position, ml_probability) tuples across all
    mod types whose single-letter code is in ``target_mod_codes``
    (e.g. ``{'a'}`` for m6A, ``{'m'}`` for 5mC, ``{'u'}`` for dU).
    Empty list on any failure (missing tags, parse error, etc.).
    """
    from fiberhmm.core.bam_reader import parse_mm_ml_per_mod_type
    try:
        mm_tag = read.get_tag('MM') if read.has_tag('MM') else (
            read.get_tag('Mm') if read.has_tag('Mm') else '')
    except (KeyError, ValueError):
        mm_tag = ''
    try:
        ml_raw = read.get_tag('ML') if read.has_tag('ML') else (
            read.get_tag('Ml') if read.has_tag('Ml') else None)
    except (KeyError, ValueError):
        ml_raw = None
    if not mm_tag or ml_raw is None:
        return []
    try:
        if len(ml_raw) == 0:
            return []
    except TypeError:
        pass
    try:
        ml_bytes = bytes(ml_raw)
    except TypeError:
        ml_bytes = ml_raw
    seq = read.query_sequence
    if seq is None:
        return []
    try:
        per_mod = parse_mm_ml_per_mod_type(mm_tag, ml_bytes, seq, read.is_reverse)
    except Exception:
        return []
    out = []
    for (base, mod_code), (pos_arr, qual_arr) in per_mod.items():
        if mod_code not in target_mod_codes:
            continue
        # Convert to plain Python ints to match the pysam.modified_bases
        # call sites below without materializing full intermediate lists.
        out.extend((int(pos), int(qual)) for pos, qual in zip(pos_arr, qual_arr))
    return out


def _extract_m6a(read, bed_out, prob_threshold: int, query_to_ref=None,
                 block_scores: bool = False,
                 haplotype_fields: bool = False) -> int:
    """Extract m6A positions from MM/ML tags as BED12 (one line per read).

    When ``block_scores=True``, appends a 13th column of comma-separated
    per-position ML values (int[blockCount] blockMl).
    """
    positions = _parse_mod_positions_safe(read, {'a'})
    if not positions:
        return 0

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    aligned_pairs = query_to_ref if query_to_ref is not None else _build_query_to_ref(read)
    n = len(aligned_pairs)

    positions_list = []  # list of (ref_pos, score)
    for query_pos, prob in positions:
        if prob < prob_threshold:
            continue
        if query_pos < 0 or query_pos >= n:
            continue
        ref_pos = int(aligned_pairs[query_pos])
        if ref_pos < 0:
            continue
        positions_list.append((ref_pos, int(prob)))

    if not positions_list:
        return 0

    positions_list.sort(key=lambda x: x[0])

    chrom_start = positions_list[0][0]
    chrom_end = positions_list[-1][0] + 1
    block_count = len(positions_list)
    block_sizes = ','.join('1' for _ in positions_list)
    block_starts = ','.join(str(pos - chrom_start) for pos, _ in positions_list)

    mean_score = int(sum(sc for _, sc in positions_list) / len(positions_list))

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{mean_score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        block_ml = ','.join(str(sc) for _, sc in positions_list)
        row += f"\t{block_ml}"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")

    return len(positions_list)


def _extract_m5c(read, bed_out, prob_threshold: int, query_to_ref=None,
                 block_scores: bool = False,
                 circular_groups: bool = False,
                 haplotype_fields: bool = False,
                 frames=None) -> int:
    """Extract DddA ``MA:ddda_mcg.`` spans or native MM/ML 5mC as BED12.

    Molecule-specific DAF calls are intervals and take precedence when present.
    Reads without an MA ddda_mcg group retain the native per-position MM/ML
    fallback used by other 5mC assays.

    When ``block_scores=True``, appends a 13th column of comma-separated
    per-position ML values (int[blockCount] blockMl). DAF spans have no quality
    byte and therefore emit zero for this compatibility column.
    """
    if query_to_ref is None:
        query_to_ref = _build_query_to_ref(read)
    ma_annotations = _parse_ma_annotations(read, DDDA_MCG_FEATURE, frames)
    if ma_annotations:
        return _extract_ma_interval_type(
            read, bed_out, DDDA_MCG_FEATURE, True, query_to_ref,
            block_scores, False,
            haplotype_fields=haplotype_fields,
            frames=frames,
        ) or 0

    positions = _parse_mod_positions_safe(read, {'m'})
    if not positions:
        return 0

    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    aligned_pairs = query_to_ref
    n = len(aligned_pairs)

    positions_list = []
    for query_pos, prob in positions:
        if prob < prob_threshold:
            continue
        if query_pos < 0 or query_pos >= n:
            continue
        ref_pos = int(aligned_pairs[query_pos])
        if ref_pos < 0:
            continue
        positions_list.append((ref_pos, int(prob)))

    if not positions_list:
        return 0

    positions_list.sort(key=lambda x: x[0])

    chrom_start = positions_list[0][0]
    chrom_end = positions_list[-1][0] + 1
    block_count = len(positions_list)
    block_sizes = ','.join('1' for _ in positions_list)
    block_starts = ','.join(str(pos - chrom_start) for pos, _ in positions_list)

    mean_score = int(sum(sc for _, sc in positions_list) / len(positions_list))

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t{mean_score}\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        block_ml = ','.join(str(sc) for _, sc in positions_list)
        row += f"\t{block_ml}"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")

    return len(positions_list)


def _extract_deam(read, bed_out, query_to_ref=None,
                  block_scores: bool = False,
                  prob_threshold: int = 0,
                  haplotype_fields: bool = False) -> int:
    """Extract DAF-seq deamination calls as BED12 (one row per read).

    Matches FiberBrowser's BAM parsing priority: first the MM/ML-native
    ``u`` (single-letter dU) or ChEBI 55797 numeric mod code, then the
    IUPAC R/Y fallback written by ``fiberhmm-daf-encode``. First
    non-empty source wins so events never get double-counted.

    ``blockMod`` flavor convention (matches FiberBrowser):
      0 = R (G -> U on the GA strand)
      1 = Y (C -> U on the CT strand)

    For the MM/ML-native path, ``prob_threshold`` (default 0 = accept
    everything) filters by the per-call ML probability, same knob as
    ``-p/--prob-threshold`` on m6a/m5c.

    BED score column 5 is constant ``255`` (IUPAC calls are deterministic;
    MM/ML calls can be filtered up front via prob_threshold).
    """
    ref_name = read.reference_name
    strand = '-' if read.is_reverse else '+'
    read_id = read.query_name

    aligned_pairs = query_to_ref if query_to_ref is not None else _build_query_to_ref(read)

    positions_list = _deam_positions_list(read, aligned_pairs, prob_threshold)

    if not positions_list:
        return 0

    positions_list.sort(key=lambda x: x[0])

    chrom_start = positions_list[0][0]
    chrom_end = positions_list[-1][0] + 1
    block_count = len(positions_list)
    block_sizes = ','.join('1' for _ in positions_list)
    block_starts = ','.join(str(pos - chrom_start) for pos, _ in positions_list)

    row = (f"{ref_name}\t{chrom_start}\t{chrom_end}\t{read_id}\t255\t{strand}\t"
           f"{chrom_start}\t{chrom_end}\t0\t{block_count}\t{block_sizes}\t{block_starts}")
    if block_scores:
        block_mod = ','.join(str(code) for _, code in positions_list)
        row += f"\t{block_mod}"
    if haplotype_fields:
        row += "\t" + "\t".join(
            str(v) for v in _haplotype_columns(read, True)
        )
    row += f"\t{_duplicate_bed_value(read)}"
    bed_out.write(row + "\n")

    return len(positions_list)


def _deam_positions_list(read, aligned_pairs, prob_threshold: int = 0):
    """Return unsorted ``[(ref_pos, flavor), ...]`` deamination calls for a read.

    Single source of truth for DAF deamination calling, shared by
    ``_extract_deam`` (BED export) and ``fiberhmm-dedup`` (PCR-duplicate
    fingerprints). Same source priority as FiberBrowser: (1) MM/ML-native
    ``u`` dU calls, (2) IUPAC R/Y in the query, (3) MD ref-mismatch fallback.
    First non-empty source wins. ``flavor``: 0 = R (G->U, GA strand),
    1 = Y (C->U, CT strand).
    """
    n = len(aligned_pairs)
    positions_list = []  # (ref_pos, code) where code: 0=R, 1=Y

    # --- Priority 1: MM/ML-native 'u' dU calls --------------------------
    # Uses our safe MM/ML parser rather than pysam's modified_bases (which
    # can segfault on unusual MM/ML layouts). Note: parse_mm_ml_per_mod_type
    # is single-char-code-only, so the rare ChEBI 55797 numeric encoding
    # isn't detected here -- users with modkit-style numeric codes should
    # run `samtools calmd` + standard encode or rely on R/Y fallback.
    from fiberhmm.core.bam_reader import parse_mm_ml_per_mod_type
    try:
        mm_tag = read.get_tag('MM') if read.has_tag('MM') else (
            read.get_tag('Mm') if read.has_tag('Mm') else '')
    except (KeyError, ValueError):
        mm_tag = ''
    try:
        ml_raw = read.get_tag('ML') if read.has_tag('ML') else (
            read.get_tag('Ml') if read.has_tag('Ml') else None)
    except (KeyError, ValueError):
        ml_raw = None
    per_mod = {}
    if mm_tag and ml_raw is not None:
        try:
            if len(ml_raw) > 0:
                ml_bytes = bytes(ml_raw) if not isinstance(ml_raw, (bytes, bytearray, memoryview)) else ml_raw
                seq = read.query_sequence
                if seq is not None:
                    per_mod = parse_mm_ml_per_mod_type(mm_tag, ml_bytes, seq, read.is_reverse)
        except Exception:
            per_mod = {}

    for (base, mod_code), (pos_arr, qual_arr) in per_mod.items():
        if mod_code != 'u':
            continue
        # Flavor: C->U = 1 (Y/CT-dea), G->U = 0 (R/GA-dea).
        b = base.upper() if isinstance(base, str) else chr(base).upper()
        # MM bases are in the original molecule frame; positions are already SEQ-frame.
        if read.is_reverse:
            b = {'C':'G','G':'C'}.get(b,b)
        if b == 'C':
            flavor = 1
        elif b == 'G':
            flavor = 0
        else:
            continue
        for query_pos, prob in zip(pos_arr.tolist(), qual_arr.tolist()):
            if prob < prob_threshold:
                continue
            if query_pos < 0 or query_pos >= n:
                continue
            ref_pos = int(aligned_pairs[query_pos])
            if ref_pos < 0:
                continue
            positions_list.append((ref_pos, flavor))

    # --- Priority 2: IUPAC R/Y in the query sequence --------------------
    if not positions_list:
        seq = read.query_sequence
        if seq:
            arr = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
            r_mask = (arr == ord('R'))
            y_mask = (arr == ord('Y'))
            mod_mask = r_mask | y_mask
            if mod_mask.any():
                for q_pos in np.where(mod_mask)[0]:
                    qi = int(q_pos)
                    if qi >= n:
                        continue
                    ref_pos = int(aligned_pairs[qi])
                    if ref_pos < 0:
                        continue
                    flavor = 1 if y_mask[qi] else 0
                    positions_list.append((ref_pos, flavor))

    # --- Priority 3: ref mismatch via MD tag ----------------------------
    # Fallback for raw DAF BAMs that were neither MM/ML-tagged nor IUPAC-
    # encoded. C->T mismatch on the ref = flavor 1 (Y/CT-dea),
    # G->A mismatch = flavor 0 (R/GA-dea). Slow (scans whole alignment)
    # so we only run it when the cheaper paths are empty and the read
    # actually carries an MD tag.
    if not positions_list and read.has_tag('MD'):
        seq = read.query_sequence
        if seq:
            # Pre-validate MD vs CIGAR so we never trigger pysam's
            # AssertionError path -- that path corrupts malloc state in
            # some pysam versions and crashes the worker later with
            # "malloc(): invalid size". Cheap check in pure Python.
            from fiberhmm.daf.encoder import md_matches_cigar
            pairs = None
            arrays = None
            md_ok = md_matches_cigar(read)
            if md_ok:
                # Vectorised equivalent of the per-pair loop below; None
                # whenever that loop must run instead.
                from fiberhmm.daf.aligned_arrays import matched_base_arrays
                arrays = matched_base_arrays(read, seq)
            if arrays is not None:
                _qpos, rpos, ref_codes, query_codes = arrays
                ct = (ref_codes == ord('C')) & (query_codes == ord('T'))
                ga = (ref_codes == ord('G')) & (query_codes == ord('A'))
                hits = np.flatnonzero(ct | ga)
                positions_list.extend(zip(
                    rpos[hits].tolist(), ct[hits].astype(np.int64).tolist()))
            elif md_ok:
                try:
                    pairs = read.get_aligned_pairs(with_seq=True)
                except Exception:
                    # Belt-and-suspenders: even with matching lengths pysam
                    # can raise on malformed inner MD (e.g. negative skips).
                    # Skip the read rather than risk corrupted state.
                    pairs = None
            if pairs:
                for qpos, rpos, ref_base in pairs:
                    if qpos is None or rpos is None or ref_base is None:
                        continue
                    ref_up = ref_base.upper()
                    q_up = seq[qpos].upper() if qpos < len(seq) else ''
                    # Only deamination-direction mismatches qualify.
                    if ref_up == 'C' and q_up == 'T':
                        positions_list.append((int(rpos), 1))
                    elif ref_up == 'G' and q_up == 'A':
                        positions_list.append((int(rpos), 0))

    return positions_list


def _interval_intersection(a_ivals, b_ivals):
    """Intersection of two lists of half-open query intervals, merged."""
    hits = []
    for a0, a1 in a_ivals:
        for b0, b1 in b_ivals:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                hits.append((lo, hi))
    hits.sort()
    merged = []
    for start, end in hits:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _extract_both_strand(read, bed_out, query_to_ref=None,
                         haplotype_fields: bool = False,
                         frames=None) -> int:
    """Write the ``deam+``/``deam-`` intersection of a duplex consensus.

    The BED12 blocks mark query spans for which both physical strands supply
    deamination evidence. Ordinary single-strand reads contribute nothing.
    The groups' frame follows the MA header rule (``frames``; ``None``:
    molecular); without frame evidence ``+``/``-`` groups are SEQ frame.
    Duplex consensus reads (fiberhmm-pair/-merge) are forward, so their
    frames coincide.
    """
    if query_to_ref is None:
        query_to_ref = _build_query_to_ref(read)
    try:
        parsed = parse_ma_tag(read.get_tag('MA'))
    except (KeyError, ValueError):
        return 0
    is_reverse = bool(read.is_reverse)
    read_length = int(parsed['read_length'])
    plus, minus = [], []
    for name, strand, _qspec, intervals in parsed['raw_types']:
        if name != 'deam':
            continue
        molecular = frames is None or frames['ma_groups'].is_molecular(name, strand)
        for start, length in intervals:
            if is_reverse and molecular:
                start, length = flip_interval_frame(
                    int(start), int(length), read_length,
                )
            interval = (int(start), int(start) + int(length))
            if strand == '+':
                plus.append(interval)
            elif strand == '-':
                minus.append(interval)
    if not plus or not minus:
        return 0

    blocks = []
    for query_start, query_end in _interval_intersection(plus, minus):
        blocks.extend(_query_span_to_ref_blocks(query_to_ref, query_start, query_end))
    if not blocks:
        return 0
    blocks.sort()
    chrom_start = blocks[0][0]
    chrom_end = max(b[1] for b in blocks)
    strand = '-' if is_reverse else '+'
    extra = list(_haplotype_columns(read, haplotype_fields))
    extra.append(_duplicate_bed_value(read))
    bed_out.write(_bed12_row(
        read.reference_name, chrom_start, chrom_end, read.query_name, 1000,
        strand, blocks, extra,
    ) + '\n')
    return len(blocks)


def _extract_var(read, bed_out, window, variant_options,
                 haplotype_fields: bool = False) -> int:
    """Write the ``var`` row(s) of a read: one block per VCF site it covers
    (``blockAllele``, ``blockBq``); see :mod:`fiberhmm.io.read_layers`."""
    from fiberhmm.io.read_layers import daf_conversion, genotype_read, pack_blocks
    end = read.reference_end
    if end is None:
        return 0
    if not window.circular_known:
        # TP:circular: reads through the origin are genotyped past it too.
        window.set_circular_from_header(read.header)
    sites = window.sites_in(int(read.reference_start), int(end))
    if not sites:
        return 0
    calls = genotype_read(read, sites, daf_conversion(read, variant_options))
    if not calls:
        return 0
    strand = '-' if read.is_reverse else '+'
    suffix = list(_haplotype_columns(read, haplotype_fields))
    suffix.append(_duplicate_bed_value(read))
    for blocks in pack_blocks(calls):
        quals = [b[3] for b in blocks if b[3] >= 0]
        score = min(255, int(sum(quals) / len(quals))) if quals else 0
        extra = [','.join(str(b[2]) for b in blocks),
                 ','.join(str(b[3]) for b in blocks)] + suffix
        bed_out.write(_bed12_row(
            read.reference_name, blocks[0][0], max(b[1] for b in blocks),
            read.query_name, score, strand, blocks, extra) + '\n')
    return len(calls)


def _extract_sv(read, bed_out, min_len: int, min_clip: int,
                haplotype_fields: bool = False) -> int:
    """Write the ``sv`` row(s) of an alignment record: one block per CIGAR
    deletion/insertion or end clip (``blockType``, ``blockLen``) plus the
    record's MAPQ, read length, flag and SA tag."""
    from fiberhmm.io.read_layers import full_read_length, pack_blocks, sa_column, sv_events
    events = sv_events(read, min_len, min_clip)
    if not events:
        return 0
    strand = '-' if read.is_reverse else '+'
    mapq = int(read.mapping_quality)
    suffix = [mapq, full_read_length(read), int(read.flag), sa_column(read)]
    suffix.extend(_haplotype_columns(read, haplotype_fields))
    suffix.append(_duplicate_bed_value(read))
    for blocks in pack_blocks(events):
        extra = [','.join(str(b[2]) for b in blocks),
                 ','.join(str(b[3]) for b in blocks)] + suffix
        bed_out.write(_bed12_row(
            read.reference_name, blocks[0][0], max(b[1] for b in blocks),
            read.query_name, min(mapq, 255), strand, blocks, extra) + '\n')
    return len(events)


def _sort_supports_parallel() -> bool:
    """True if the system ``sort`` is GNU coreutils (supports --parallel).

    BSD/macOS ``sort`` has neither ``--parallel`` nor ``--version``; passing
    ``--parallel`` there is a hard error, so we feature-detect once.
    """
    try:
        out = subprocess.run(['sort', '--version'], capture_output=True,
                             text=True)
        return out.returncode == 0 and 'GNU coreutils' in out.stdout
    except (FileNotFoundError, OSError):
        return False


def _build_sort_cmd(in_path: str, out_path: str, tmp_dir: Optional[str],
                    sort_mem: Optional[str], sort_parallel: int):
    """Assemble a fast ``sort`` invocation for the concatenated BED.

    Speed levers, all optional and safe to combine:
      - ``LC_ALL=C`` -- byte-wise compare instead of locale collation; the
        single biggest win for ASCII BED and always correct for our keys.
      - ``-S <mem>`` -- in-memory buffer; bigger = fewer temp-file merge
        passes. Portable to both GNU and BSD sort.
      - ``--parallel=<n>`` -- GNU-only; gated behind feature detection.
      - ``-T <dir>`` -- keep spill files on the extract temp volume rather
        than a possibly-small /tmp.

    Returns (cmd_list, env_dict).
    """
    env = dict(os.environ)
    env['LC_ALL'] = 'C'
    cmd = ['sort', '-k1,1', '-k2,2n']
    if sort_mem:
        cmd.append(f'-S{sort_mem}')
    if tmp_dir:
        cmd.extend(['-T', tmp_dir])
    if sort_parallel and sort_parallel > 1 and _sort_supports_parallel():
        cmd.append(f'--parallel={sort_parallel}')
    cmd.extend([in_path, '-o', out_path])
    return cmd, env


def _temporary_index_if_missing(input_bam: str, temp_dir: str) -> Optional[str]:
    """Path of a temporary CSI index for an unindexed ``input_bam``, else None.

    An existing index is used as htslib finds it (``.bai`` or ``.csi``, next
    to the BAM), so a CSI-only index is honoured and nothing is written next
    to the input (whose directory may be read-only). Without one the BAM is
    indexed into ``temp_dir``; an unsorted BAM cannot be, which is reported as
    a RuntimeError naming the fix.
    """
    with pysam.AlignmentFile(input_bam, 'rb', check_sq=False) as bam:
        if bam.has_index():
            return None
    index_path = os.path.join(temp_dir, os.path.basename(input_bam) + '.csi')
    print("Input BAM has no index; indexing it into a temporary file "
          "(run samtools index to skip this step)...")
    try:
        pysam.index('-c', input_bam, index_path)
    except pysam.utils.SamtoolsError as exc:
        raise RuntimeError(
            f"cannot index {input_bam} ({str(exc).strip()}); fiberhmm-extract "
            "needs a coordinate-sorted BAM: run samtools sort, then "
            "samtools index") from exc
    return index_path


class ExtractFrameError(ValueError):
    """The header cannot decide the frame of the legacy footprint tags."""


def extract_tags_parallel(input_bam: str, output_beds, extract_types,
                          n_cores: int = 1, region_size: int = 10_000_000,
                          min_mapq: int = 0, prob_threshold: int = 125,
                          with_scores: bool = True,
                          min_tq: int = 50,
                          block_scores: bool = False,
                          circular_groups: bool = False,
                          skip_scaffolds: bool = False,
                          chroms: Optional[Set[str]] = None,
                          sort_mem: Optional[str] = None,
                          sort_parallel: int = 0,
                          haplotype_fields: bool = False,
                          input_frame: str = 'auto',
                          variants=None,
                          sv_min_len: int = 30,
                          sv_min_clip: int = 100,
                          regions=None,
                          discovery=None):
    """Extract one or more tag types from BAM in a single region-parallel pass.

    All requested extract types share a single BAM traversal + a single
    query->ref mapping computation per read, which is 2-5× faster than
    running extract N times when N types are requested (the default).

    Args:
        output_beds: dict mapping extract_type -> output bed path.  The old
            signature (single str for one type) is also accepted for back
            compat — in that case extract_types is a string.
        extract_types: list of extract types to process, or a single string.
        input_frame: frame of legacy ns/nl/as/al: ``auto`` (the @PG
            provenance rule, as recall-tfs), ``molecular`` or ``query``.
        variants: :class:`fiberhmm.io.read_layers.VariantOptions` for the
            ``var`` type (required with it), or ``'discover'``: discover the
            sites from the reads first (:func:`resolve_discovered_variants`,
            with ``discovery`` a
            :class:`fiberhmm.io.variant_discovery.DiscoveryOptions`; the VCF is
            cached in ``discovery.cache_dir`` or next to the var BED). An
            unindexed VCF/BCF is indexed into the run's temporary directory.
        regions: ``(chrom, start, end)`` windows to extract (reads overlapping
            them); None = every selected contig. ``chroms`` /
            ``skip_scaffolds`` still apply.
        sv_min_len / sv_min_clip: ``sv`` thresholds (CIGAR I/D length, end
            clip length).

    Returns: (n_reads_processed, {extract_type: n_features})

    Raises :class:`ExtractFrameError` when nucleosome/MSP extraction needs
    the legacy-tag frame and the header cannot decide it.
    """
    start_time = time.time()

    # Back-compat: accept single-type string args
    if isinstance(extract_types, str):
        extract_types = [extract_types]
    if isinstance(output_beds, str):
        if len(extract_types) != 1:
            raise ValueError("output_beds as string requires exactly one extract_type")
        output_beds = {extract_types[0]: output_beds}
    extract_types = list(extract_types)
    # Back-compat: the nucleosome type was named 'footprint' through 2.13.x.
    extract_types = ['nucleosome' if t == 'footprint' else t for t in extract_types]
    output_beds = {('nucleosome' if k == 'footprint' else k): v
                   for k, v in output_beds.items()}

    if 'var' in extract_types and variants is None:
        raise ValueError("the 'var' type needs variants=VariantOptions(...)")
    if 'var' in extract_types and isinstance(variants, str):
        if variants != 'discover':
            raise ValueError("variants must be VariantOptions(...) or 'discover'")
        variants, _result = resolve_discovered_variants(
            input_bam, discovery, regions=regions, chroms=chroms,
            skip_scaffolds=skip_scaffolds,
            out_dir=os.path.dirname(os.path.abspath(output_beds['var'])))
    with pysam.AlignmentFile(input_bam, 'rb', check_sq=False) as bam:
        frames = resolve_extract_frames(bam.header, input_frame)
    if set(extract_types) & {'nucleosome', 'msp', 'tf', 'm5c', 'bothstrand'}:
        from fiberhmm.io.annotation_frame import warn_if_frames_unverifiable
        warn_if_frames_unverifiable(input_bam)
    if 'nucleosome' in extract_types or 'msp' in extract_types:
        # Only these fall back to legacy ns/nl/as/al.
        from fiberhmm.io.annotation_frame import ambiguous_frame_message
        if frames['legacy'] is None:
            raise ExtractFrameError(ambiguous_frame_message(frames['legacy_reason']))
        if input_frame == 'auto' and not frames['legacy_dot_molecular']:
            print(f"Legacy ns/nl/as/al frame: {frames['legacy']} ({frames['legacy_reason']})")

    # Get regions
    windows = regions
    regions, left_open = plan_extract_regions(input_bam, region_size, skip_scaffolds,
                                              chroms, windows)
    print(f"Processing {len(regions)} regions with {n_cores} cores "
          f"(types: {', '.join(extract_types)})...")

    # Create temp directory
    temp_dir = tempfile.mkdtemp(prefix='extract_tags_')

    try:
        # Workers fetch by region, so they need an index: an existing one
        # (.bai or .csi, as htslib finds it), else a temporary CSI index.
        index_filename = _temporary_index_if_missing(input_bam, temp_dir)
        if 'var' in extract_types:
            import dataclasses

            from fiberhmm.io.read_layers import prepare_indexed_vcf
            indexed = prepare_indexed_vcf(variants.path, temp_dir)
            if indexed != variants.path:
                print(f"  [var] {os.path.basename(variants.path)} has no index; "
                      "indexed a temporary copy (bgzip + tabix it to skip this)")
                variants = dataclasses.replace(variants, path=indexed)
        params = {
            'index_filename': index_filename,
            'extract_types': extract_types,
            'min_mapq': min_mapq,
            'prob_threshold': prob_threshold,
            'with_scores': with_scores,
            'min_tq': min_tq,
            'block_scores': block_scores,
            'circular_groups': circular_groups,
            'haplotype_fields': haplotype_fields,
            'frames': frames,
            'variants': variants,
            'sv_min_len': sv_min_len,
            'sv_min_clip': sv_min_clip,
            'left_open': left_open,
        }

        # Work items: per region, a dict of {type: temp_bed_path}
        work_items = []
        for i, region in enumerate(regions):
            per_type_beds = {
                t: os.path.join(temp_dir, f'region_{i:06d}_{t}.bed')
                for t in extract_types
            }
            work_items.append((region, input_bam, per_type_beds))

        total_reads = 0
        chimeras_skipped = 0
        total_features = {t: 0 for t in extract_types}
        # {extract_type: [(region_idx, temp_bed_path)]}
        temp_beds_by_type = {t: [] for t in extract_types}
        completed = 0
        failed_regions = []

        with ProcessPoolExecutor(
            max_workers=n_cores,
            initializer=_init_extract_worker,
            initargs=(params,)
        ) as executor:
            futures = {executor.submit(_extract_region_worker, item): i
                      for i, item in enumerate(work_items)}

            for future in as_completed(futures):
                completed += 1
                try:
                    temp_bed_paths, n_reads, n_feats = future.result()
                    total_reads += n_reads
                    chimeras_skipped += n_feats.get('chimeras_skipped', 0)
                    for t in extract_types:
                        total_features[t] += n_feats.get(t, 0)
                        tb = temp_bed_paths.get(t)
                        if tb and os.path.exists(tb) and os.path.getsize(tb) > 0:
                            temp_beds_by_type[t].append((futures[future], tb))
                except Exception as e:
                    failed_regions.append(work_items[futures[future]][0])
                    print(f"\nWorker error in region "
                          f"{work_items[futures[future]][0]}: {e}")

                elapsed = time.time() - start_time
                rate = total_reads / elapsed if elapsed > 0 else 0
                feat_str = ' '.join(f"{t}={total_features[t]:,}" for t in extract_types)
                progress(f"  Regions: {completed}/{len(regions)} | Reads: {total_reads:,} | {feat_str} | {rate:.0f} reads/s")
        progress_end()

        if failed_regions:
            raise RuntimeError(
                f"{len(failed_regions)} of {len(regions)} region worker(s) "
                f"failed (first: {failed_regions[0]}); no BED output was "
                "written. See the worker traceback(s) above."
            )

        # Concatenate + sort per type. Each final BED is assembled in a hidden
        # sibling and renamed into place only when complete.
        for t in extract_types:
            beds = sorted(temp_beds_by_type[t], key=lambda x: x[0])
            out_path = output_beds[t]
            print(f"  [{t}] concatenating {len(beds)} region BEDs...")
            with atomic_output(out_path) as partial_path:
                with open(partial_path, 'w') as outf:
                    for _, tb in beds:
                        with open(tb, 'r') as inf:
                            shutil.copyfileobj(inf, outf)
                if os.path.getsize(partial_path) > 0:
                    print(f"  [{t}] sorting BED...")
                    # Beside the output (same filesystem) so the rename is
                    # atomic even when the system temp dir is another device.
                    sorted_bed = partial_path + '.sorted'
                    try:
                        sort_cmd, sort_env = _build_sort_cmd(
                            partial_path, sorted_bed, temp_dir, sort_mem,
                            sort_parallel)
                        subprocess.run(sort_cmd, check=True, env=sort_env)
                        os.replace(sorted_bed, partial_path)
                    finally:
                        if os.path.exists(sorted_bed):
                            os.remove(sorted_bed)

        elapsed = time.time() - start_time
        feat_summary = ', '.join(f"{t}: {total_features[t]:,}" for t in extract_types)
        print(f"Completed in {elapsed:.1f}s: {total_reads:,} reads -> {feat_summary}")

        if chimeras_skipped:
            print(f"  QC-fail strand-swap chimeras skipped: {chimeras_skipped:,}", file=sys.stderr)
        return total_reads, total_features

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def bed_to_bigbed(bed_path: str, bigbed_path: str, chrom_sizes: Dict[str, int],
                   bed_type: str = 'bed12',
                   extract_type: Optional[str] = None,
                   block_scores: bool = False,
                   sample_name: Optional[str] = None,
                   circular_groups: bool = False,
                   haplotype_fields: bool = False,
                   source_note: Optional[str] = None,
                   msp_aq_ambiguous: bool = False) -> bool:
    """Convert BED to bigBed using bedToBigBed.

    If ``extract_type`` matches a FiberHMM autoSQL schema
    (nucleosome/msp/tf/m6a/m5c), embed the schema via ``-as=`` so the
    bigBed is self-identifying -- browsers will see the table name
    (e.g. ``fiberhmm_tf``) and description when the file is loaded.

    When ``block_scores=True`` the matching BED12+N schema is used and
    the bedToBigBed ``-type`` flag is set to ``bed12+N`` (N depends on
    extract_type; see fiberhmm.io.autosql.EXTRA_FIELD_COUNTS).

    Args:
        bed_path: Input BED file
        bigbed_path: Output bigBed file
        chrom_sizes: Dict of chromosome sizes
        bed_type: 'bed12' for all FiberHMM outputs
        extract_type: One of nucleosome/msp/tf/m6a/m5c to embed the
            matching autoSQL schema; None to skip schema embedding.
        block_scores: If True, expect BED12+N input (per-block quality
            columns appended) and use the matching autoSQL variant.
        msp_aq_ambiguous: Describe the MSP ``aq`` score as of ambiguous
            provenance (source BAM from FiberHMM <= 3.2.1 apply, see
            ``read_filters.header_aq_may_be_fiberhmm``), not as FIRE.
    """
    from fiberhmm.io.autosql import (
        CIRCULAR_FIELD_COUNT,
        DUPLICATE_FIELD_COUNT,
        EXTRA_FIELD_COUNTS,
        HAPLOTYPE_FIELD_COUNT,
        LAYER_FIELD_COUNTS,
        write_autosql_for,
    )

    sizes_file = bed_path + '.sizes'
    with open(sizes_file, 'w') as f:
        for chrom, size in sorted(chrom_sizes.items()):
            f.write(f"{chrom}\t{size}\n")

    as_file = (write_autosql_for(extract_type, block_scores=block_scores,
                                  sample_name=sample_name,
                                  circular_groups=circular_groups,
                                  haplotype_fields=haplotype_fields,
                                  source_note=source_note,
                                  msp_aq_ambiguous=msp_aq_ambiguous)
               if extract_type else None)

    n_extra = EXTRA_FIELD_COUNTS.get(extract_type, 0) if block_scores else 0
    # var/sv: their own columns are always written.
    n_extra += LAYER_FIELD_COUNTS.get(extract_type, 0)
    if circular_groups:
        n_extra += CIRCULAR_FIELD_COUNT
    if haplotype_fields:
        n_extra += HAPLOTYPE_FIELD_COUNT
    if as_file:
        n_extra += DUPLICATE_FIELD_COUNT

    try:
        cmd = ['bedToBigBed']
        if as_file:
            cmd.append(f'-as={as_file}')
        if bed_type == 'bed12':
            type_flag = f'-type=bed12+{n_extra}' if n_extra > 0 else '-type=bed12'
            cmd.append(type_flag)
        partial_bigbed = temporary_output_path(bigbed_path)
        cmd.extend([bed_path, sizes_file, partial_bigbed])

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"bedToBigBed error: {result.stderr}")
            if os.path.exists(partial_bigbed):
                os.remove(partial_bigbed)
            return False

        os.replace(partial_bigbed, bigbed_path)
        return True

    except FileNotFoundError:
        print("Warning: bedToBigBed not found in PATH. Skipping bigBed conversion.")
        print("Install with: conda install -c bioconda ucsc-bedtobigbed")
        return False

    finally:
        if as_file and os.path.exists(as_file):
            try:
                os.remove(as_file)
            except Exception:
                pass
        if os.path.exists(sizes_file):
            try:
                os.remove(sizes_file)
            except (PermissionError, OSError) as e:
                print(f"  Warning: Could not remove temp file {sizes_file}: {e}")


def _looks_like_fiber_seq(diag: Dict[str, object]) -> bool:
    """Return True when the BAM sniff looks like a fiber-seq BAM and
    therefore has no deamination signal to extract (Hia5 is a
    methyltransferase). Used to auto-skip --deam in --all mode.

    Fiber-seq signature: MM/ML carries m6A (``A+a`` / ``T-a``) or 5mC
    (``C+m``) subtypes, AND no dU code (``+u`` / ``+55797``), AND no
    R/Y IUPAC in the sequence, AND no ``st`` strand tag.
    """
    subs = diag.get('mm_subtypes') or []
    # Normalize subtypes: strip '.' / '?' mode suffixes that some
    # tools append (SAM 1.7+ spec). We only care about the base/mod letters.
    cores = set()
    for s in subs:
        cores.add(s.rstrip('.?').upper())
    has_m6a = any(c in ('A+A', 'T-A') for c in cores)
    has_m5c = any(c in ('C+M', 'C-M') for c in cores)
    has_u_code = any(('+U' in c) or ('+55797' in c) for c in cores)
    has_ry = bool(diag.get('has_ry_in_seq'))
    # Note: `st` tag not currently tracked in diag; treated as absent.
    return (has_m6a or has_m5c) and not has_u_code and not has_ry


def diagnose_bam_tags(input_bam: str, n_reads: int = 20) -> Dict[str, object]:
    """Sniff the first N mapped reads and report which sources each
    extract type can work from. Reports per-source presence counts
    plus a ``summary`` string for immediate user feedback.

    Matches FiberBrowser's diagnose_bam_tags detection priority so
    the user can predict which tracks will populate before the heavy
    pass runs.
    """
    import re

    from fiberhmm.daf.encoder import md_matches_cigar
    counts = {
        'reads_scanned': 0,
        # Footprint / MSP / TF tags
        'has_ns_nl': 0, 'has_as_al': 0, 'has_MA_AQ': 0,
        'has_MA_ddda_mcg': 0,
        # fibertools >= 0.13 Ma (read only without MA) and the annotation
        # types seen in MA/Ma, e.g. {'nuc', 'msp', 'fire'}
        'has_Ma': 0, 'ma_features': set(),
        # Modified-base tags
        'has_MM': 0, 'has_ML': 0,
        'mm_subtypes': set(),
        # DAF-specific
        'has_ry_in_seq': 0, 'has_md_only': 0,
        # MD/CIGAR consistency: reads where the MD tag disagrees with
        # the CIGAR's reference-consuming op total (common on stale
        # consensus BAMs). Affected reads are silently skipped for
        # --deam path-3 extraction.
        'md_bad_cigar': 0,
    }
    mm_re = re.compile(r'([ACGTUN])([+-])([a-z0-9]+|\d+)', re.IGNORECASE)

    try:
        with pysam.AlignmentFile(input_bam, 'rb', check_sq=False) as bam:
            for read in bam:
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                counts['reads_scanned'] += 1

                if has_array_tag_pair(read, 'ns', 'nl'):
                    counts['has_ns_nl'] += 1
                if has_array_tag_pair(read, 'as', 'al'):
                    counts['has_as_al'] += 1
                if read.has_tag('MA') and read.has_tag('AQ'):
                    counts['has_MA_AQ'] += 1
                ma_tags = annotation_tags(read)
                if ma_tags is not None:
                    if ma_tags[3] == 'Ma':
                        counts['has_Ma'] += 1
                    try:
                        groups = [group for group in str(ma_tags[0]).split(';')[1:]
                                  if group]
                        counts['ma_features'].update(
                            re.split(r'[.+-]', group.partition(':')[0], 1)[0]
                            for group in groups)
                        if any(
                            group.partition(':')[0].split('.', 1)[0]
                            == DDDA_MCG_FEATURE
                            for group in groups
                        ):
                            counts['has_MA_ddda_mcg'] += 1
                    except Exception:
                        pass

                mm_present = read.has_tag('MM') or read.has_tag('Mm')
                ml_present = read.has_tag('ML') or read.has_tag('Ml')
                if mm_present:
                    counts['has_MM'] += 1
                    try:
                        mm_str = (read.get_tag('MM') if read.has_tag('MM')
                                  else read.get_tag('Mm'))
                        for m in mm_re.finditer(mm_str):
                            counts['mm_subtypes'].add(
                                f"{m.group(1).upper()}{m.group(2)}{m.group(3)}")
                    except Exception:
                        pass
                if ml_present:
                    counts['has_ML'] += 1

                seq = read.query_sequence
                if seq and ('R' in seq or 'Y' in seq):
                    counts['has_ry_in_seq'] += 1

                if read.has_tag('MD') and not md_matches_cigar(read):
                    counts['md_bad_cigar'] += 1

                has_md = read.has_tag('MD')
                has_mod_source = mm_present or (seq and ('R' in seq or 'Y' in seq))
                if has_md and not has_mod_source:
                    counts['has_md_only'] += 1

                if counts['reads_scanned'] >= n_reads:
                    break
    except (ValueError, OSError):
        pass

    n = counts['reads_scanned']
    counts['mm_subtypes'] = sorted(counts['mm_subtypes'])
    counts['ma_features'] = sorted(counts['ma_features'])

    if n == 0:
        counts['summary'] = "no mapped reads in first sniff — extract will be empty"
        return counts

    def frac(k):
        return f"{k}/{n}"

    parts = []
    if counts['has_ns_nl']:
        parts.append(f"ns/nl={frac(counts['has_ns_nl'])}")
    if counts['has_as_al']:
        parts.append(f"as/al={frac(counts['has_as_al'])}")
    if counts['has_MA_AQ']:
        parts.append(f"MA/AQ={frac(counts['has_MA_AQ'])}")
    if counts['has_Ma']:
        parts.append(f"Ma={frac(counts['has_Ma'])}")
    if counts['has_MA_ddda_mcg']:
        parts.append(
            f"MA-{DDDA_MCG_FEATURE}={frac(counts['has_MA_ddda_mcg'])}"
        )
    if counts['has_MM']:
        sub = (' [' + ','.join(counts['mm_subtypes']) + ']'
               if counts['mm_subtypes'] else '')
        parts.append(f"MM/ML={frac(counts['has_MM'])}{sub}")
    if counts['has_ry_in_seq']:
        parts.append(f"R/Y-in-seq={frac(counts['has_ry_in_seq'])}")
    if counts['has_md_only']:
        parts.append(f"MD-only={frac(counts['has_md_only'])}")

    counts['summary'] = (', '.join(parts) if parts
                         else 'no FiberHMM / modification tags detected '
                              f'in first {n} mapped reads')
    return counts


def _print_tag_diagnostic(diag: Dict[str, object], extract_types: list) -> None:
    """Print a short summary of detected tags + the tracks they'll populate."""
    print(f"Tag scan (first {diag['reads_scanned']} mapped reads): {diag['summary']}")

    # Predict which tracks will have content.
    predicted = {}
    if diag['has_ns_nl']:
        predicted['nucleosome'] = 'ns/nl'
    if diag['has_as_al']:
        predicted['msp'] = 'as/al'
    if diag['has_MA_AQ']:
        predicted['tf'] = 'MA/AQ tf. annotations'
        predicted['bothstrand'] = 'MA deam+/deam- (duplex consensus reads)'
    ma_features = diag.get('ma_features', ())
    ma_label = 'MA' if diag['has_MA_AQ'] or not diag.get('has_Ma') else 'Ma'
    for track, feature in (('nucleosome', 'nuc'), ('msp', 'msp'), ('tf', 'tf')):
        if track not in predicted and feature in ma_features:
            predicted[track] = f'{ma_label} {feature}. annotations'
    if diag['has_MM'] and any('a' in s.lower() for s in diag['mm_subtypes']):
        predicted['m6a'] = 'MM/ML (A+a)'
    if diag.get('has_MA_ddda_mcg'):
        predicted['m5c'] = f'MA {DDDA_MCG_FEATURE}. spans'
    elif diag['has_MM'] and any('+m' in s.lower() or '-m' in s.lower()
                                 for s in diag['mm_subtypes']):
        predicted['m5c'] = 'MM/ML (C+m)'
    # deam: any of MM/ML u, R/Y in seq, or MD-only
    mm_has_u = any(('+u' in s.lower() or '+55797' in s)
                   for s in diag['mm_subtypes'])
    if mm_has_u:
        predicted['deam'] = 'MM/ML (u / 55797)'
    elif diag['has_ry_in_seq']:
        predicted['deam'] = 'R/Y in sequence'
    elif diag['has_md_only']:
        predicted['deam'] = 'MD-only (path-3 fallback)'

    predicted['sv'] = 'CIGAR / clips / SA'
    predicted['var'] = 'VCF sites'
    expected = []
    not_detected = []
    for t in extract_types:
        if t in predicted:
            expected.append(f"{t}[{predicted[t]}]")
        else:
            not_detected.append(t)
    if expected:
        print(f"  will populate: {', '.join(expected)}")
    if not_detected:
        print("  not detected in sniff (sparse annotations may still be present): "
              + ", ".join(not_detected))

    # Warn about stale MD tags (common on consensus BAMs). Only flag when
    # --deam actually depends on MD (i.e. no MM/ML u code and no R/Y in
    # sequence) AND we saw bad MD in the sniff. The reads themselves are
    # fine; this is just a stale annotation that silently drops --deam
    # extraction on affected reads.
    md_bad = diag.get('md_bad_cigar', 0)
    if md_bad and 'deam' in extract_types and not any(
        p for p in (predicted.get('deam'), )
        if p and ('MM/ML' in p or 'R/Y' in p)
    ):
        n = diag.get('reads_scanned', 0)
        print(
            f"\n  NOTE: {md_bad}/{n} of the sniffed reads have MD tags that\n"
            f"  disagree with their CIGAR (typical of consensus BAMs where\n"
            f"  MD was inherited stale after CIGAR was recomputed).\n"
            f"  These reads will be SKIPPED for --deam only; other tracks\n"
            f"  extract normally. The reads themselves are not corrupt --\n"
            f"  the CIGAR is still correct, only the MD annotation is stale.\n"
            f"  To recover --deam calls for those reads, regenerate MD with:\n"
            f"    samtools calmd -b aligned.bam ref.fa > fixed.bam"
        )
    print()


EXTRACT_PROB_THRESHOLD = 125


def _default_extract_prob_threshold(path: str) -> int:
    """Chemistry preset for a FiberHMM BAM: 248 for Hia5 Nanopore, else 125.

    Read from the BAM's FIBERHMM-CHEMISTRY declaration (or a pre-declaration
    fiberhmm-call @PG record); a BAM without either keeps 125.
    """
    from fiberhmm.models import (
        declared_prob_threshold_chemistry,
        default_prob_threshold,
    )
    try:
        with pysam.AlignmentFile(path, 'rb', check_sq=False) as bam:
            enzyme, seq = declared_prob_threshold_chemistry(bam.header)
    except (OSError, ValueError):
        enzyme = seq = None
    return default_prob_threshold(enzyme, seq, EXTRACT_PROB_THRESHOLD)


def discovery_options_from_args(args):
    """:class:`fiberhmm.io.variant_discovery.DiscoveryOptions` from the CLI."""
    from fiberhmm.io.variant_discovery import (
        DafScreenParams, DiscoveryOptions, PileupParams,
    )
    read_groups = []
    for item in args.variants_read_groups or ():
        read_groups.extend(x for x in item.split(',') if x)
    return DiscoveryOptions(
        caller=args.variant_caller,
        pool=tuple(args.variants_pool or ()),
        per_bam=args.variants_per_bam,
        read_groups=tuple(read_groups),
        rg_sample=args.variants_rg_sample,
        sample_name=args.variants_pool_name,
        cache_dir=args.variant_cache,
        reference=args.reference,
        chunk_bp=args.variants_chunk_size,
        cores=max(1, args.cores),
        pileup=PileupParams(
            min_depth=args.pileup_min_depth,
            min_alt_reads=args.pileup_min_alt_reads,
            min_alt_fraction=args.pileup_min_alt_fraction,
            min_baseq=args.pileup_min_baseq,
            min_mapq=args.pileup_min_mapq,
            strand_bias_p=args.pileup_strand_bias_p,
            homopolymer=args.pileup_homopolymer,
            homopolymer_len=args.pileup_homopolymer_len,
            max_indel_fraction=args.pileup_max_indel_fraction,
            mod_filter=args.pileup_mod_filter,
            mod_min_methylation=args.pileup_mod_min_methylation,
            mod_max_alt_fraction=args.pileup_mod_max_alt_fraction,
            mod_prob_threshold=args.prob_threshold,
            hom_alt_fraction=args.pileup_hom_alt_fraction,
        ),
        daf=DafScreenParams(
            min_fraction=args.daf_snp_min_fraction,
            min_depth=args.daf_snp_min_depth,
            min_alt_fibers=args.daf_snp_min_alt_fibers,
        ),
    )


def write_discovery_sidecar(path: str, result, vcf_path: str, var_output: Optional[str]) -> None:
    """``<dataset>_var.discovery.json``: which caller and VCF made the var layer."""
    import json

    from fiberhmm import __version__
    from fiberhmm.io.read_layers import vcf_md5
    payload = {
        'fiberhmm_version': __version__,
        'variants': 'discover',
        'caller': result.caller,
        'caller_reason': result.caller_reason,
        'vcf': os.path.basename(vcf_path),
        'vcf_md5': vcf_md5(vcf_path),
        'cache_vcf': result.vcf,
        'cache_key': result.key,
        'cache_sidecar': result.sidecar,
        'reused': result.reused,
        'n_records': result.n_records,
        'n_pass': result.n_pass,
        'var_output': os.path.basename(var_output) if var_output else None,
    }
    tmp = path + '.tmp'
    with open(tmp, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(tmp, path)


def _resolve_variants(args, all_mode: bool, extract_types: list, windows=None,
                      chroms=None):
    """``(VariantOptions or None, autoSQL source note or None, discovery
    result or None)`` for the var layer; drops ``var`` from ``extract_types``
    when ``--all`` finds no VCF. ``--variants discover`` runs (or reuses)
    variant discovery and then takes the VCF path. Exits 2 on an unusable
    ``--variants``."""
    from fiberhmm.io.autosql import vcf_source_note
    from fiberhmm.io.read_layers import (
        VariantOptions, bam_looks_daf, find_daf_snp_vcf, vcf_contigs, vcf_md5, vcf_samples,
    )
    path = args.variants
    discovery = None
    if path == 'discover':
        from fiberhmm.io.variant_discovery import VariantDiscoveryError
        try:
            found, discovery = resolve_discovered_variants(
                args.input, discovery_options_from_args(args), regions=windows,
                chroms=chroms, skip_scaffolds=args.skip_scaffolds, out_dir=args.outdir)
        except (VariantDiscoveryError, ValueError, OSError) as exc:
            print(f"fiberhmm-extract: error: --variants discover: {exc}", file=sys.stderr)
            sys.exit(2)
        path = found.path
        print(f"var layer: discovered VCF {path} (caller={discovery.caller}, "
              f"{'reused' if discovery.reused else 'rebuilt'}, key {discovery.key[:12]}, "
              f"{discovery.n_pass:,} PASS of {discovery.n_records:,} records)")
    elif path == 'auto' or (path is None and all_mode):
        found, tried = find_daf_snp_vcf(args.input)
        if found is None:
            if path == 'auto':
                print("fiberhmm-extract: error: --variants auto found no DAF SNP VCF; "
                      "looked for:\n  " + "\n  ".join(tried), file=sys.stderr)
                sys.exit(2)
            print("Note: no VCF for the var layer (pass --variants VCF or "
                  "--variants discover); skipping var.")
            return None, None, None
        path = found
        print(f"var layer: using the DAF SNP screen VCF {path}")
        if 'var' not in extract_types:
            extract_types.append('var')
    if path is None:
        return None, None, None
    if not os.path.isfile(path):
        print(f"fiberhmm-extract: error: --variants file not found: {path}", file=sys.stderr)
        sys.exit(2)
    try:
        samples = vcf_samples(path)
    except (OSError, ValueError) as exc:
        print(f"fiberhmm-extract: error: cannot read VCF {path}: {exc}", file=sys.stderr)
        sys.exit(2)
    if args.variants_sample is not None and args.variants_sample not in samples:
        print(f"fiberhmm-extract: error: sample {args.variants_sample!r} is not in "
              f"{path} (samples: {', '.join(samples) or 'none'})", file=sys.stderr)
        sys.exit(2)
    if args.variants_het_only and args.variants_sample is None:
        print("fiberhmm-extract: error: --variants-het-only needs --variants-sample",
              file=sys.stderr)
        sys.exit(2)
    contigs = vcf_contigs(path)
    if contigs is not None:
        bam_contigs = set(get_chrom_sizes(args.input))
        if not contigs & bam_contigs:
            print(f"  WARNING: {os.path.basename(path)} shares no contig name with the "
                  "BAM (chr1 vs 1?); the var layer will be empty.", file=sys.stderr)
    bam_is_daf = args.variants_daf == 'auto' and bam_looks_daf(args.input)
    options = VariantOptions(
        path=path, source_path=path,
        pass_only=args.variants_pass_only,
        sample=args.variants_sample,
        het_only=args.variants_het_only,
        max_allele_len=args.variants_max_len,
        daf=args.variants_daf,
        bam_is_daf=bam_is_daf,
    )
    print(f"var layer: {path} (sample={args.variants_sample or '*'}, "
          f"pass_only={'on' if args.variants_pass_only else 'off'}, "
          f"DAF handling={'on' if args.variants_daf == 'on' or bam_is_daf else args.variants_daf})")
    return options, vcf_source_note(path, vcf_md5(path), args.variants_sample), discovery


def main():
    parser = argparse.ArgumentParser(
        description='Extract tags from FiberHMM-tagged BAMs to BED12/bigBed',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default: extract all types to bigBed in same directory as input
    fiberhmm-extract -i tagged.bam

    # Extract only nucleosomes
    fiberhmm-extract -i tagged.bam --nucleosome

    # Extract to specific directory with 8 cores
    fiberhmm-extract -i tagged.bam -o output/ -c 8

    # Keep BED files (in addition to bigBed)
    fiberhmm-extract -i tagged.bam --keep-bed

    # Per-read alleles at a sample's heterozygous sites, and SV signatures
    fiberhmm-extract -i tagged.bam --variants calls.vcf.gz \\
        --variants-sample HG002 --variants-het-only --sv

    # One command: discover SNVs in the reads, then var + sv bigBeds
    fiberhmm-extract -i tagged.bam --variants discover --sv -c 8
        """
    )

    parser.add_argument('-i', '--input', required=True, help='Input tagged BAM file')
    parser.add_argument('-o', '--outdir', default=None, help='Output directory (default: same as input)')
    parser.add_argument('-c', '--cores', type=int, default=1, help='Number of CPU cores')

    # Tag types (default: all)
    parser.add_argument('--nucleosome', '--footprint', dest='nucleosome',
                        action='store_true',
                        help='Extract nucleosomes (ns/nl or MA nuc tags). '
                             '(--footprint is a deprecated alias.)')
    parser.add_argument('--msp', action='store_true', help='Extract MSPs (as/al tags)')
    parser.add_argument('--tf', action='store_true',
                        help='Extract TF/Pol II footprints from MA/AQ tag (tf.QQQ). '
                             'Requires a BAM called by fiberhmm-call or fiberhmm-recall-tfs '
                             '(not --downstream-compat). See --min-tq for the quality floor.')
    parser.add_argument('--min-tq', type=int, default=50,
                        help='Minimum TF quality (tq) to extract. 0-255 scale where '
                             'tq = min(255, round(LLR * 10)). Default 50 (LLR >= 5 '
                             'nats, ~148:1 likelihood ratio), the per-interval cost every '
                             'bundled preset calls with, so it keeps essentially every '
                             'call. Set 0 for every emitted call, 100+ for a stricter view.')
    parser.add_argument('--m6a', action='store_true', help='Extract m6A positions')
    parser.add_argument('--m5c', action='store_true',
                        help='Extract DddA MA ddda_mcg spans, or native MM/ML 5mC positions')
    parser.add_argument('--deam', action='store_true',
                        help='Extract DAF-seq deamination calls. Priority: '
                             '(1) MM/ML-native dU calls (mod code "u" or ChEBI 55797); '
                             '(2) IUPAC R/Y codes in the query sequence '
                             '(fiberhmm-daf-encode output); '
                             '(3) MD-tag ref mismatches as a fallback for raw DAF BAMs. '
                             'First non-empty source wins per read. blockMod: '
                             '0 = R/GA-dea, 1 = Y/CT-dea, matching FiberBrowser flavor codes.')
    parser.add_argument('--both-strand', '--bothstrand', dest='both_strand',
                        action='store_true',
                        help='Extract the deam+ / deam- intersection of paired '
                             'DddA consensus reads as a BED12 coverage overlay.')
    parser.add_argument('--variants', metavar='VCF|auto|discover', default=None,
                        help='Extract the var layer: the allele each read carries at the '
                             'sites of a VCF/BCF (SNVs, MNVs and indels up to '
                             '--variants-max-len; symbolic/SV alleles skipped). Any standard '
                             'VCF works (DeepVariant/Clair3, vg deconstruct, the DAF SNP VCF). '
                             '"auto" uses the DAF SNP screen VCF of this BAM '
                             '(qc/<stem>.daf_snps.vcf, or the path its fiberhmm-call @PG '
                             'records) and fails if there is none. "discover" finds SNVs in '
                             'the reads first (DAF SNP screen for DAF data, a conservative '
                             'pileup screen for Fiber-seq; see --variant-caller), caches the '
                             'VCF per pooled sample and uses it.')
    discover = parser.add_argument_group(
        'variant discovery (--variants discover)',
        'One VCF per pooled sample (the input BAM plus --variants-pool BAMs), cached '
        'in --variant-cache (default: the output folder) under a key over the inputs, '
        'regions, caller, parameters and FiberHMM version; reused while the key holds. '
        'The pileup caller is a screen for browsing, not a genotyper: for '
        'publication-grade genotypes call with DeepVariant or Clair3 and pass the VCF.')
    discover.add_argument('--variant-caller', choices=['auto', 'daf', 'pileup'],
                          default=D.VARIANT_CALLER,
                          help='auto (default): the DAF SNP screen when the BAM is DAF '
                               '(header, or reads with R/Y, st or dU), else pileup.')
    discover.add_argument('--variant-cache', metavar='DIR', default=None,
                          help='Folder for the discovered VCF (default: the output folder). '
                               'A VCF cached elsewhere is copied beside the var bigBed.')
    discover.add_argument('--variants-pool', metavar='BAM', action='append', default=None,
                          help='Another BAM of the same sample, pooled with -i for '
                               'discovery (repeatable; same reference contigs).')
    discover.add_argument('--variants-per-bam', action='store_true',
                          help='Discover from the input BAM alone (ignore --variants-pool).')
    discover.add_argument('--variants-read-groups', metavar='ID[,ID]', action='append',
                          default=None,
                          help='Discover only from reads of these @RG IDs (repeatable).')
    discover.add_argument('--variants-rg-sample', metavar='SM', default=None,
                          help='Discover only from reads of read groups with this SM.')
    discover.add_argument('--variants-pool-name', metavar='NAME', default=None,
                          help='Sample name for the VCF (default: the BAM stem, '
                               '"<stem>_pool" when pooled).')
    discover.add_argument('--variants-chunk-size', type=int, default=D.VARIANT_CHUNK_BP,
                          help='Discovery chunk (bp; default %(default)s). Chunks run on '
                               '--cores workers; finished chunks are kept, so an '
                               'interrupted run resumes.')
    discover.add_argument('--reference', metavar='FASTA', default=None,
                          help='Indexed reference FASTA. The pileup caller takes REF from '
                               'it; without it, from MD tags or =/X CIGARs (a site no read '
                               'matches is then skipped). DAF: the screen\'s fallback for '
                               'reads lacking MD.')
    discover.add_argument('--pileup-min-depth', type=int, default=D.PILEUP_MIN_DEPTH,
                          help='Pileup: minimum high-quality depth (default %(default)s).')
    discover.add_argument('--pileup-min-alt-reads', type=int, default=D.PILEUP_MIN_ALT_READS,
                          help='Pileup: minimum ALT reads (default %(default)s).')
    discover.add_argument('--pileup-min-alt-fraction', type=float,
                          default=D.PILEUP_MIN_ALT_FRACTION,
                          help='Pileup: minimum ALT fraction (default %(default)s).')
    discover.add_argument('--pileup-min-baseq', type=int, default=D.PILEUP_MIN_BASEQ,
                          help='Pileup: minimum base quality (default %(default)s).')
    discover.add_argument('--pileup-min-mapq', type=int, default=D.PILEUP_MIN_MAPQ,
                          help='Pileup: minimum MAPQ (default %(default)s; independent '
                               'of -q, which filters the extracted reads).')
    discover.add_argument('--pileup-strand-bias-p', type=float, default=D.PILEUP_STRAND_BIAS_P,
                          help='Pileup: FILTER StrandBias below this Fisher p '
                               '(default %(default)s).')
    discover.add_argument('--pileup-homopolymer', choices=['auto', 'on', 'off'],
                          default=D.PILEUP_HOMOPOLYMER,
                          help='Pileup: FILTER Homopolymer at sites in or next to a '
                               'reference run of --pileup-homopolymer-len. auto (default): '
                               'on unless the header says PacBio.')
    discover.add_argument('--pileup-homopolymer-len', type=int,
                          default=D.PILEUP_HOMOPOLYMER_LEN,
                          help='Pileup: homopolymer run length (default %(default)s).')
    discover.add_argument('--pileup-max-indel-fraction', type=float,
                          default=D.PILEUP_MAX_INDEL_FRACTION,
                          help='Pileup: FILTER IndelNear when this fraction of reads '
                               'delete the site (default %(default)s).')
    discover.add_argument('--pileup-mod-filter', action=argparse.BooleanOptionalAction,
                          default=True,
                          help='Pileup: FILTER ModArtifact at A/T sites whose REF reads are '
                               'often m6A-called while the ALT fraction is low (default on).')
    discover.add_argument('--pileup-mod-min-methylation', type=float,
                          default=D.PILEUP_MOD_MIN_METHYLATION,
                          help='Pileup: REF-read m6A fraction for ModArtifact '
                               '(default %(default)s).')
    discover.add_argument('--pileup-mod-max-alt-fraction', type=float,
                          default=D.PILEUP_MOD_MAX_ALT_FRACTION,
                          help='Pileup: ModArtifact only below this ALT fraction '
                               '(default %(default)s).')
    discover.add_argument('--pileup-hom-alt-fraction', type=float,
                          default=D.PILEUP_HOM_ALT_FRACTION,
                          help='Pileup: GT 1/1 at this ALT fraction, else 0/1 '
                               '(default %(default)s).')
    discover.add_argument('--daf-snp-min-fraction', type=float, default=D.DAF_SNP_MIN_FRACTION,
                          help='DAF screen: minimum mismatch fraction in each direction '
                               '(default %(default)s, as fiberhmm-daf-snps).')
    discover.add_argument('--daf-snp-min-depth', type=int, default=D.DAF_SNP_MIN_DEPTH,
                          help='DAF screen: minimum depth in each direction '
                               '(default %(default)s).')
    discover.add_argument('--daf-snp-min-alt-fibers', type=int,
                          default=D.DAF_SNP_MIN_ALT_FIBERS,
                          help='DAF screen: minimum mismatch fibers in each direction '
                               '(default %(default)s).')
    parser.add_argument('--variants-sample', metavar='NAME', default=None,
                        help='Keep only sites where this VCF sample\'s GT carries an ALT allele.')
    parser.add_argument('--variants-het-only', action='store_true',
                        help='With --variants-sample: keep only heterozygous sites.')
    parser.add_argument('--variants-pass-only', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Keep only sites whose FILTER is PASS or missing (default on; '
                             '--no-variants-pass-only keeps every record).')
    parser.add_argument('--variants-max-len', type=int, default=50,
                        help='Longest REF/ALT allele kept, not counting the VCF anchor base '
                             '(default 50). Longer alleles are never matched.')
    parser.add_argument('--variants-daf', choices=['auto', 'on', 'off'], default='auto',
                        help='DAF conversion handling for var: a T on a C->T read (A on a G->A '
                             'read) may be a converted C (G), so a site where several alleles '
                             'fit is coded -3. auto (default): for BAMs that declare DAF and '
                             'reads carrying R/Y or st; on: every read; off: never.')
    parser.add_argument('--sv', action='store_true',
                        help='Extract the sv layer: per-read CIGAR deletions/insertions >= '
                             '--sv-min-len, end clips >= --sv-min-clip and the SA tag, with '
                             'supplementary records as their own rows.')
    parser.add_argument('--sv-min-len', type=int, default=30,
                        help='Smallest CIGAR deletion/insertion written to sv (default 30).')
    parser.add_argument('--sv-min-clip', type=int, default=100,
                        help='Smallest soft+hard clip written to sv (default 100).')
    parser.add_argument('--all', action='store_true',
                        help='Extract all tag types (default if none specified): every '
                             'track plus sv, and var when a VCF is available (--variants, '
                             'or the DAF SNP screen VCF found next to the BAM).')

    # Output options (default: bigbed)
    parser.add_argument('--bed-only', action='store_true', help='Output BED only (no bigBed)')
    parser.add_argument('--keep-bed', action='store_true', help='Keep BED files when creating bigBed')
    # Legacy flag for compatibility
    parser.add_argument('--bigbed', action='store_true', help=argparse.SUPPRESS)

    # Filtering
    parser.add_argument('-q', '--min-mapq', type=int, default=0, help='Min mapping quality (default: 0, no filtering)')
    parser.add_argument('-p', '--prob-threshold', type=int, default=None,
                        help='Min probability for native MM/ML m6a/m5c/dU calls '
                             '(0-255). Default: 248 when the BAM declares Hia5 '
                             'Nanopore (FIBERHMM-CHEMISTRY header), 125 '
                             'otherwise. Not applied to DddA MA ddda_mcg spans '
                             'or to R/Y/MD deaminations (binary).')
    parser.add_argument('--no-scores', action='store_true', help='Omit scores from output')
    parser.add_argument('--block-scores', action='store_true',
                        help='Append per-block quality as extra BED column(s) (BED12+N). '
                             'nucleosome -> blockNq/blockEl/blockEr, msp -> blockAq, '
                             'm6a/native-m5c -> blockMl (DddA ddda_mcg spans -> 0), '
                             'tf -> blockTq/blockEl/blockEr. bigBed uses -type=bed12+N and '
                             'the matching autoSQL schema so FiberBrowser/UCSC can surface '
                             'per-feature quality without a sidecar database.')
    parser.add_argument('--circular-groups', action='store_true',
                        help='Append circId/circPart/circParts/molStart/molLength columns '
                             'and preserve MA/AN groups for circular wrapped nucleosome, '
                             'MSP, and TF features.')
    parser.add_argument('--haplotype-fields', action='store_true',
                        help='Append scalar hp and ps columns copied from the source BAM '
                             'HP/PS tags after every other optional BED field. Missing or '
                             'non-integer tags are written as -1. Off by default to preserve '
                             'the existing BED/bigBed schema byte-for-byte.')
    parser.add_argument('--sample-name', default=None,
                        help='Sample/dataset identifier to embed in the autoSQL '
                             'description of every output bigBed ("Sample: <name>. ..."). '
                             'Default: BAM basename stem. Lets downstream tools match '
                             'a bigBed to its source without filename parsing.')

    # Region options
    parser.add_argument('--input-frame', choices=['auto', 'molecular', 'query'], default='auto',
                        help='Coordinate frame of legacy ns/nl/as/al tags (read when a read has no MA '
                             'nuc/msp). "auto" (default) follows the @PG provenance, as '
                             'fiberhmm-recall-tfs: the last footprint writer decides (fibertools, '
                             'and FiberHMM declaring coord=molecular -> molecular; FiberHMM <= 2.12 '
                             '-> query); a header with no evidence (stripped @PG) is read as query, '
                             'except reads whose MA has a "." nuc/msp/tf group (molecular). Merged '
                             'histories that disagree stop the run. MA follows its own header rule.')
    parser.add_argument('--region-size', type=int, default=10_000_000, help='Region size for parallel')
    parser.add_argument('--skip-scaffolds', action='store_true', help='Skip scaffold chromosomes')
    parser.add_argument('--chroms', type=str, help='Comma-separated chromosomes to process')
    parser.add_argument('--region', metavar='CHROM[:START-END]', action='append', default=None,
                        help='Only reads overlapping this region (1-based inclusive, as '
                             'samtools; repeatable). Applies to every layer and to '
                             '--variants discover.')
    parser.add_argument('--regions-bed', metavar='BED', default=None,
                        help='Only reads overlapping these BED intervals (0-based); '
                             'combined with --region.')

    # Sort tuning (the post-extract BED sort can dominate runtime on
    # deep/whole-genome BAMs).
    parser.add_argument('--sort-mem', '-S', default='1G',
                        help='Memory buffer for the BED sort, passed to '
                             '`sort -S` (e.g. 4G, 8G, or 50%% on GNU sort). '
                             'Bigger = fewer temp-file merge passes = faster. '
                             'Default 1G; pass an empty string to disable. '
                             'The sort also runs under LC_ALL=C regardless, '
                             'which alone is a large speedup.')
    parser.add_argument('--sort-parallel', type=int, default=0,
                        help='Threads for the BED sort (GNU coreutils only; '
                             'ignored on BSD/macOS sort). 0 = use --cores. '
                             'Feature-detected, so safe to leave on.')

    from fiberhmm.cli.common import add_version_args
    add_version_args(parser)
    args = parser.parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # ML threshold: explicit, else the BAM's declared chemistry preset
    # (Hia5 Nanopore 248, otherwise 125).
    if args.prob_threshold is None:
        args.prob_threshold = _default_extract_prob_threshold(args.input)

    # Default output directory to input file's directory
    if args.outdir is None:
        args.outdir = os.path.dirname(os.path.abspath(args.input))
        if not args.outdir:
            args.outdir = '.'

    # Determine what to extract (default: all)
    extract_types = []
    any_selected = (args.nucleosome or args.msp or args.tf or
                    args.m6a or args.m5c or args.deam or args.both_strand
                    or args.sv or args.variants is not None)
    all_mode = args.all or not any_selected
    if all_mode:
        extract_types = [
            'nucleosome', 'msp', 'tf', 'm6a', 'm5c', 'deam', 'bothstrand', 'sv',
        ]
        if args.variants is not None:
            extract_types.append('var')
    else:
        if args.nucleosome:
            extract_types.append('nucleosome')
        if args.msp:
            extract_types.append('msp')
        if args.tf:
            extract_types.append('tf')
        if args.m6a:
            extract_types.append('m6a')
        if args.m5c:
            extract_types.append('m5c')
        if args.deam:
            extract_types.append('deam')
        if args.both_strand:
            extract_types.append('bothstrand')
        if args.sv:
            extract_types.append('sv')
        if args.variants is not None:
            extract_types.append('var')

    # Default to bigbed unless --bed-only specified
    make_bigbed = not args.bed_only

    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)

    # Parse chromosome filter
    chroms = None
    if args.chroms:
        chroms = set(args.chroms.split(','))

    windows = None
    if args.region or args.regions_bed:
        lengths = get_chrom_sizes(args.input)
        try:
            windows = [parse_region_arg(r, lengths) for r in args.region or ()]
            if args.regions_bed:
                windows += read_regions_bed(args.regions_bed, lengths)
        except (OSError, ValueError) as exc:
            print(f"fiberhmm-extract: error: {exc}", file=sys.stderr)
            sys.exit(2)

    variant_options, variant_note, discovery = _resolve_variants(
        args, all_mode, extract_types, windows=windows, chroms=chroms)

    # Get dataset name (file prefix + default sample_name).
    dataset = os.path.basename(args.input).replace('.bam', '').replace('_footprints', '')
    sample_name = args.sample_name or dataset

    # Get chrom sizes — only required for bigBed conversion
    chrom_sizes = get_chrom_sizes(args.input) if make_bigbed else {}
    # An aq in a BAM from FiberHMM <= 3.2.1 apply (no annotation contract)
    # may be FiberHMM's MSP posterior: the MSP schema then says so.
    msp_aq_ambiguous = False
    if make_bigbed and 'msp' in extract_types:
        from fiberhmm.inference.read_filters import header_aq_may_be_fiberhmm
        try:
            with pysam.AlignmentFile(args.input, check_sq=False) as _bam:
                msp_aq_ambiguous = header_aq_may_be_fiberhmm(_bam.header)
        except (OSError, ValueError):
            msp_aq_ambiguous = False

    print(f"Input: {args.input}")
    print(f"Output: {args.outdir}")
    print(f"Extract types: {', '.join(extract_types)}")
    print(f"Cores: {args.cores}")
    print(f"ML threshold (native MM/ML): {args.prob_threshold}")
    print()

    # Quick tag sniff so the user knows which tracks will populate.
    diag = diagnose_bam_tags(args.input, n_reads=20)

    # Auto-skip --deam on fiber-seq BAMs (m6A/5mC tags, no deaminase signature).
    # Hia5/m6A fiber-seq has no deaminations to extract, and on surjected or
    # otherwise MD-weird BAMs the path-3 MD walker can segfault the worker
    # (pysam AssertionError → heap corruption → lost m6a/m5c writes). If the
    # user explicitly passed --deam we honor their intent; if --deam was
    # swept in by --all / default we drop it here.
    if ('deam' in extract_types and not args.deam
            and _looks_like_fiber_seq(diag)):
        extract_types.remove('deam')
        print(
            "Auto-skipping --deam: BAM looks like fiber-seq (MM/ML has "
            "m6A/5mC subtypes, no dU code, no R/Y). Hia5 is a methyltransferase, "
            "not a deaminase -- no deamination calls to extract. Pass --deam "
            "explicitly to override."
        )

    _print_tag_diagnostic(diag, extract_types)

    # Single region-parallel pass for ALL requested types.  Each worker
    # opens the BAM once, iterates once, builds the query->ref mapping
    # once per read, and writes to N per-type output BEDs.  N× faster
    # than running the old one-type-at-a-time loop.
    output_beds = {
        t: os.path.join(args.outdir, f"{dataset}_{t}.bed") for t in extract_types
    }
    bb_paths = {
        t: os.path.join(args.outdir, f"{dataset}_{t}.bb") for t in extract_types
    }
    print(f"=== Extracting {', '.join(extract_types)} (single pass) ===")
    try:
        n_reads, n_features = extract_tags_parallel(
            input_bam=args.input,
            output_beds=output_beds,
            extract_types=extract_types,
            n_cores=args.cores,
            region_size=args.region_size,
            min_mapq=args.min_mapq,
            prob_threshold=args.prob_threshold,
            with_scores=not args.no_scores,
            min_tq=args.min_tq,
            block_scores=args.block_scores,
            circular_groups=args.circular_groups,
            haplotype_fields=args.haplotype_fields,
            skip_scaffolds=args.skip_scaffolds,
            chroms=chroms,
            sort_mem=args.sort_mem,
            sort_parallel=args.sort_parallel or args.cores,
            input_frame=args.input_frame,
            variants=variant_options,
            sv_min_len=args.sv_min_len,
            sv_min_clip=args.sv_min_clip,
            regions=windows,
        )
    except ExtractFrameError as exc:
        print(f"fiberhmm-extract: error: {exc}", file=sys.stderr)
        sys.exit(2)
    except (RuntimeError, RegionPlanError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print()
    # Reads that run through the origin of a TP:circular contig have
    # coordinates past its end; split those rows at the origin.
    from fiberhmm.io.circular_bed import (
        block_column_count,
        circular_contig_sizes,
        fold_circular_bed,
    )
    circular_sizes = circular_contig_sizes(args.input)
    bigbed_failures = []
    for extract_type in extract_types:
        feats = n_features.get(extract_type, 0)
        bed_path = output_beds[extract_type]
        bb_path = bb_paths[extract_type]
        if feats and circular_sizes:
            folded = fold_circular_bed(
                bed_path, circular_sizes,
                block_column_count(extract_type, args.block_scores))
            if folded:
                print(f"  [{extract_type}] {folded:,} rows split at a circular origin")

        if feats == 0:
            print(f"  [{extract_type}] no features, skipping")
            if os.path.exists(bed_path):
                try:
                    os.remove(bed_path)
                except (PermissionError, OSError):
                    pass
            continue

        print(f"  [{extract_type}] BED: {bed_path}")

        if make_bigbed:
            print(f"  [{extract_type}] converting to bigBed...")
            circular_groups_for_type = (
                args.circular_groups and extract_type in ('nucleosome', 'msp', 'tf')
            )
            if bed_to_bigbed(bed_path, bb_path, chrom_sizes, 'bed12',
                              extract_type=extract_type,
                              block_scores=args.block_scores,
                              sample_name=sample_name,
                              circular_groups=circular_groups_for_type,
                              haplotype_fields=args.haplotype_fields,
                              source_note=(variant_note if extract_type == 'var'
                                           else None),
                              msp_aq_ambiguous=(msp_aq_ambiguous
                                                and extract_type == 'msp')):
                print(f"  [{extract_type}] bigBed: {bb_path}")
                if not args.keep_bed:
                    try:
                        os.remove(bed_path)
                    except (PermissionError, OSError) as e:
                        print(f"  Warning: Could not remove BED file: {e}")
            elif shutil.which('bedToBigBed'):
                # A missing bedToBigBed is a documented soft fallback (BED
                # only); a failing one is an error.
                bigbed_failures.append(extract_type)

    if discovery is not None and 'var' in extract_types:
        var_out = None
        if n_features.get('var', 0):
            var_out = (bb_paths['var'] if make_bigbed and os.path.exists(bb_paths['var'])
                       else output_beds['var'])
        sidecar = os.path.join(args.outdir, f"{dataset}_var.discovery.json")
        write_discovery_sidecar(sidecar, discovery, variant_options.path, var_out)
        print(f"  [var] discovery record: {sidecar}")

    if bigbed_failures:
        print(f"error: bedToBigBed failed for {', '.join(bigbed_failures)}; "
              "the BED file(s) were kept.", file=sys.stderr)
        sys.exit(1)

    print("\nDone!")


if __name__ == '__main__':
    main()
