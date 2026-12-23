"""Tests for splitting BED12 blocks across CIGAR D/N deletions in fiberhmm-extract.

GitHub issue #19: mapping only the outer endpoints of a molecular (query)
annotation absorbed intervening CIGAR ``D``/``N`` gaps into BED ``blockSizes``
(e.g., turning a 30 bp TF footprint spanning a 1200 bp deletion into a single
1230 bp block).  Features must split at ``D``/``N`` reference jumps while
remaining contiguous across query insertions (``I``).
"""
from __future__ import annotations

import io
from array import array

import pysam

from fiberhmm.cli.extract_tags import (
    _extract_both_strand,
    _extract_footprints,
    _extract_m5c,
    _extract_msps,
    _extract_tfs,
    _query_span_to_ref_block,
    _query_span_to_ref_blocks,
    extract_tags_parallel,
)
from fiberhmm.core.bam_reader import cigar_to_query_ref
from fiberhmm.io.ma_tags import format_aq_array, format_ma_tag

REF_START = 10_000


def _make_read(
    cigartuples,
    *,
    is_reverse: bool = False,
    ref_start: int = REF_START,
    name: str = 'r1',
):
    qlen = sum(length for op, length in cigartuples if op in (0, 1, 4, 7, 8))
    header = pysam.AlignmentHeader.from_dict(
        {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': 'chr1', 'LN': 100_000}]}
    )
    read = pysam.AlignedSegment(header)
    read.query_name = name
    read.query_sequence = 'A' * qlen
    read.flag = 16 if is_reverse else 0
    read.reference_id = 0
    read.reference_start = ref_start
    read.mapping_quality = 60
    read.cigartuples = cigartuples
    return read, qlen


def _parse_bed12(line: str):
    cols = line.rstrip('\n').split('\t')
    chrom_start = int(cols[1])
    chrom_end = int(cols[2])
    block_count = int(cols[9])
    sizes = [int(x) for x in cols[10].split(',') if x]
    offsets = [int(x) for x in cols[11].split(',') if x]
    blocks = [(chrom_start + o, chrom_start + o + s) for o, s in zip(offsets, sizes)]
    # Validate fundamental BED12 invariants on every parsed row.
    assert len(sizes) == len(offsets) == block_count
    assert offsets[0] == 0
    assert blocks[0][0] == chrom_start
    assert blocks[-1][1] == chrom_end
    for (s0, e0), (s1, e1) in zip(blocks, blocks[1:]):
        assert s0 < e0 <= s1 < e1
    return cols, blocks, sizes


def test_query_span_to_ref_blocks_contiguous_and_insertion_stay_single_block():
    # 50M 15I 50M -> aligned ref is strictly contiguous [10000, 10100)
    read, _ = _make_read([(0, 50), (1, 15), (0, 50)])
    q2r = cigar_to_query_ref(read)

    # Normal contiguous feature (no indels)
    assert _query_span_to_ref_blocks(q2r, 10, 40) == [(REF_START + 10, REF_START + 40)]
    # Feature straddling the 15 bp insertion stays ONE contiguous reference block
    assert _query_span_to_ref_blocks(q2r, 40, 75) == [(REF_START + 40, REF_START + 60)]
    # Feature starting/ending inside the insertion snaps cleanly
    assert _query_span_to_ref_blocks(q2r, 50, 75) == [(REF_START + 50, REF_START + 60)]
    assert _query_span_to_ref_blocks(q2r, 40, 65) == [(REF_START + 40, REF_START + 50)]
    # Entirely inside the insertion -> empty
    assert _query_span_to_ref_blocks(q2r, 50, 65) == []
    # Back-compat outer span wrapper agrees
    assert _query_span_to_ref_block(q2r, 40, 75) == (REF_START + 40, REF_START + 60)


def test_query_span_to_ref_blocks_splits_on_deletion_and_skip():
    # 40M 1200D 40M 500N 40M
    read, _ = _make_read([(0, 40), (2, 1200), (0, 40), (3, 500), (0, 40)])
    q2r = cigar_to_query_ref(read)

    # Single deletion (D): 30 bp molecular TF spanning 1200D splits into 15 + 15 bp
    blocks_d = _query_span_to_ref_blocks(q2r, 25, 55)
    assert blocks_d == [
        (REF_START + 25, REF_START + 40),
        (REF_START + 1240, REF_START + 1255),
    ]
    assert sum(e - s for s, e in blocks_d) == 30

    # Single splice skip (N): 20 bp span across 500N splits into 10 + 10 bp
    blocks_n = _query_span_to_ref_blocks(q2r, 70, 90)
    assert blocks_n == [
        (REF_START + 1270, REF_START + 1280),
        (REF_START + 1780, REF_START + 1790),
    ]

    # Multiple gaps (both D and N) inside one feature -> 3 blocks
    blocks_multi = _query_span_to_ref_blocks(q2r, 30, 90)
    assert blocks_multi == [
        (REF_START + 30, REF_START + 40),
        (REF_START + 1240, REF_START + 1280),
        (REF_START + 1780, REF_START + 1790),
    ]

    # Adjacent features ending/starting exactly at the deletion boundary do NOT split
    assert _query_span_to_ref_blocks(q2r, 20, 40) == [(REF_START + 20, REF_START + 40)]
    assert _query_span_to_ref_blocks(q2r, 40, 60) == [(REF_START + 1240, REF_START + 1260)]

    # Single-base fragment on one side of a deletion
    assert _query_span_to_ref_blocks(q2r, 39, 45) == [
        (REF_START + 39, REF_START + 40),
        (REF_START + 1240, REF_START + 1245),
    ]


def test_query_span_to_ref_blocks_mixed_insertion_deletion_and_softclips():
    # 20S 30M 10I 1500D 5I 30M 20S
    read, qlen = _make_read(
        [(4, 20), (0, 30), (1, 10), (2, 1500), (1, 5), (0, 30), (4, 20)]
    )
    q2r = cigar_to_query_ref(read)

    # Feature spans both soft clips, both insertions, and the 1500D deletion
    blocks = _query_span_to_ref_blocks(q2r, 10, qlen - 10)
    assert blocks == [
        (REF_START, REF_START + 30),
        (REF_START + 1530, REF_START + 1560),
    ]


def test_query_span_to_ref_blocks_splits_on_1bp_deletion():
    read, _ = _make_read([(0, 20), (2, 1), (0, 20)])
    q2r = cigar_to_query_ref(read)
    assert _query_span_to_ref_blocks(q2r, 15, 25) == [
        (REF_START + 15, REF_START + 20),
        (REF_START + 21, REF_START + 26),
    ]


def test_tf_spanning_large_deletion_splits_without_inflating_size_and_keeps_block_scores():
    # 50M 1200D 50M -> 100 bp read with 1200 bp deletion at query pos 50
    read, qlen = _make_read([(0, 50), (2, 1200), (0, 50)])
    # TF1 spans the deletion [35, 65) (30 bp); TF2 is contiguous [75, 95) (20 bp)
    ma = format_ma_tag(qlen, nuc_intervals=[], msp_intervals=[], tf_intervals=[(35, 30), (75, 20)])
    aq = format_aq_array(
        nq_values=[],
        tf_q_values=[180, 220],
        tf_lq_values=[11, 33],
        tf_rq_values=[22, 44],
    )
    read.set_tag('MA', ma)
    read.set_tag('AQ', aq)
    q2r = cigar_to_query_ref(read)

    buf = io.StringIO()
    n = _extract_tfs(read, buf, with_scores=True, min_tq=50, query_to_ref=q2r, block_scores=True)
    assert n == 3  # TF1 split into 2 blocks + TF2 = 3 BED12 blocks

    cols, blocks, sizes = _parse_bed12(buf.getvalue())
    assert blocks == [
        (REF_START + 35, REF_START + 50),
        (REF_START + 1250, REF_START + 1265),
        (REF_START + 1275, REF_START + 1295),
    ]
    assert sizes == [15, 15, 20]
    assert max(sizes) < 100  # no >1000 bp inflation across the 1200D deletion!
    # Each split block of TF1 inherits TF1's (tq, el, er); len == blockCount == 3
    assert cols[12] == '180,180,220'
    assert cols[13] == '11,11,33'
    assert cols[14] == '22,22,44'
    assert cols[15] == '0'


def test_reverse_strand_ma_and_legacy_deletions_split_and_swap_edge_quals():
    # 50M 1000D 50M on reverse strand (qlen = 100)
    read, qlen = _make_read([(0, 50), (2, 1000), (0, 50)], is_reverse=True)
    # Molecular [35, 60) -> flipped to SEQ [40, 65) -> 10 bp before D + 15 bp after D
    ma = format_ma_tag(
        qlen,
        nuc_intervals=[(35, 25)],
        msp_intervals=[],
        tf_intervals=[(35, 25)],
        nuc_qual_spec='QQQ',
    )
    aq = format_aq_array(
        nq_values=[210],
        nuc_lq_values=[12],
        nuc_rq_values=[34],
        tf_q_values=[175],
        tf_lq_values=[56],
        tf_rq_values=[78],
    )
    read.set_tag('MA', ma)
    read.set_tag('AQ', aq)
    q2r = cigar_to_query_ref(read)

    # TF on reverse strand
    tf_buf = io.StringIO()
    assert _extract_tfs(read, tf_buf, with_scores=True, min_tq=0, query_to_ref=q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(tf_buf.getvalue())
    assert cols[5] == '-'
    assert blocks == [
        (REF_START + 40, REF_START + 50),
        (REF_START + 1050, REF_START + 1065),
    ]
    assert sizes == [10, 15]
    # On reverse reads, el<->er are swapped to genomic left/right order
    assert cols[12] == '175,175'
    assert cols[13] == '78,78'
    assert cols[14] == '56,56'

    # Nucleosome (MA nuc.QQQ) on reverse strand
    nuc_buf = io.StringIO()
    assert _extract_footprints(read, nuc_buf, with_scores=True, query_to_ref=q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(nuc_buf.getvalue())
    assert blocks == [
        (REF_START + 40, REF_START + 50),
        (REF_START + 1050, REF_START + 1065),
    ]
    assert cols[12] == '210,210'
    assert cols[13] == '34,34'
    assert cols[14] == '12,12'

    # Legacy ns/nl and as/al on reverse strand (no MA tag)
    leg_read, _ = _make_read([(0, 50), (2, 1000), (0, 50)], is_reverse=True)
    leg_read.set_tag('ns', array('I', [35]))
    leg_read.set_tag('nl', array('I', [25]))
    leg_read.set_tag('nq', array('B', [199]))
    leg_read.set_tag('as', array('I', [35]))
    leg_read.set_tag('al', array('I', [25]))
    leg_read.set_tag('aq', array('B', [145]))

    leg_nuc = io.StringIO()
    assert _extract_footprints(leg_read, leg_nuc, with_scores=True, query_to_ref=q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(leg_nuc.getvalue())
    assert blocks == [(REF_START + 40, REF_START + 50), (REF_START + 1050, REF_START + 1065)]
    assert cols[12] == '199,199'
    assert cols[13] == '0,0'
    assert cols[14] == '0,0'

    leg_msp = io.StringIO()
    assert _extract_msps(leg_read, leg_msp, with_scores=True, query_to_ref=q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(leg_msp.getvalue())
    assert blocks == [(REF_START + 40, REF_START + 50), (REF_START + 1050, REF_START + 1065)]
    assert cols[12] == '145,145'


def test_circular_groups_splits_blocks_within_each_piece_row():
    # Read of length 200 with a 600 bp deletion at query pos 20: 20M 600D 180M
    read, qlen = _make_read([(0, 20), (2, 600), (0, 180)], ref_start=0)
    # Wrapped TF across origin: piece 1 [0, 40) spans 600D; piece 2 [180, 200) is contiguous
    read.set_tag('MA', f'{qlen};tf.QQQ:1-40,181-20')
    read.set_tag('AQ', array('B', [180, 20, 30, 180, 20, 30]))
    read.set_tag('AN', 'fhw_tf_0,fhw_tf_0')
    q2r = cigar_to_query_ref(read)

    buf = io.StringIO()
    n = _extract_tfs(
        read,
        buf,
        with_scores=True,
        min_tq=0,
        query_to_ref=q2r,
        block_scores=True,
        circular_groups=True,
    )
    assert n == 3  # 2 blocks in piece 1 + 1 block in piece 2

    lines = buf.getvalue().rstrip('\n').splitlines()
    # One row per circular piece (circPart 1/2 and 2/2 stay intact!)
    assert len(lines) == 2

    cols0, blocks0, sizes0 = _parse_bed12(lines[0])
    assert blocks0 == [(0, 20), (620, 640)]
    assert sizes0 == [20, 20]
    assert int(cols0[9]) == 2
    # blockTq, blockEl, blockEr each have length == blockCount == 2
    assert cols0[12:15] == ['180,180', '20,20', '30,30']
    assert cols0[15:20] == ['fhw_tf_0', '1', '2', '180', '60']
    assert cols0[20] == '0'

    cols1, blocks1, sizes1 = _parse_bed12(lines[1])
    assert blocks1 == [(780, 800)]
    assert sizes1 == [20]
    assert int(cols1[9]) == 1
    assert cols1[12:15] == ['180', '20', '30']
    assert cols1[15:20] == ['fhw_tf_0', '2', '2', '180', '60']
    assert cols1[20] == '0'


def test_msp_m5c_and_bothstrand_split_across_deletions():
    # 30M 400D 30M 10I 30M
    read, qlen = _make_read([(0, 30), (2, 400), (0, 30), (1, 10), (0, 30)])
    read.set_tag(
        'MA',
        f'{qlen};msp.:11-70;ddda_mcg.:11-70;deam+.:11-70;deam-.:16-65',
    )
    q2r = cigar_to_query_ref(read)

    # MSP spans [10, 80): 20 bp before 400D + 40 bp after 400D (across 10I without splitting!)
    msp_buf = io.StringIO()
    assert _extract_msps(read, msp_buf, False, q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(msp_buf.getvalue())
    assert blocks == [(REF_START + 10, REF_START + 30), (REF_START + 430, REF_START + 470)]
    assert sizes == [20, 40]
    assert cols[12] == '0,0'

    # DddA m5C span
    m5c_buf = io.StringIO()
    assert _extract_m5c(read, m5c_buf, 125, q2r, block_scores=True) == 2
    cols, blocks, sizes = _parse_bed12(m5c_buf.getvalue())
    assert blocks == [(REF_START + 10, REF_START + 30), (REF_START + 430, REF_START + 470)]
    assert cols[12] == '0,0'

    # Both-strand duplex intersection [15, 80)
    bs_buf = io.StringIO()
    assert _extract_both_strand(read, bs_buf, q2r) == 2
    _, blocks, sizes = _parse_bed12(bs_buf.getvalue())
    assert blocks == [(REF_START + 15, REF_START + 30), (REF_START + 430, REF_START + 470)]
    assert sizes == [15, 40]


def test_extract_tags_parallel_end_to_end_footprint_msp_tf_with_deletion(tmp_path):
    bam_path = tmp_path / 'del_test.bam'
    header = pysam.AlignmentHeader.from_dict(
        {
            'HD': {'VN': '1.6', 'SO': 'coordinate'},
            'SQ': [{'SN': 'chr1', 'LN': 50_000}],
            'CO': ['FIBERHMM-ANNOTATION-CONTRACT: version=2; coord=molecular'],
        }
    )
    # 20S 40M 1500D 40M 10I 40M 20S (qlen = 170)
    cigar = [(4, 20), (0, 40), (2, 1500), (0, 40), (1, 10), (0, 40), (4, 20)]
    qlen = 170
    read = pysam.AlignedSegment(header)
    read.query_name = 'read_del'
    read.query_sequence = 'A' * qlen
    read.flag = 0
    read.reference_id = 0
    read.reference_start = 5000
    read.mapping_quality = 60
    read.cigartuples = cigar
    # Nuc [10, 80) (clipped start + 1500D), MSP [50, 125) (1500D + 10I), TF [50, 75) (1500D)
    read.set_tag(
        'MA',
        format_ma_tag(
            qlen,
            nuc_intervals=[(10, 70)],
            msp_intervals=[(50, 75)],
            tf_intervals=[(50, 25)],
            nuc_qual_spec='QQQ',
        ),
    )
    read.set_tag(
        'AQ',
        format_aq_array(
            nq_values=[205],
            nuc_lq_values=[10],
            nuc_rq_values=[20],
            tf_q_values=[190],
            tf_lq_values=[15],
            tf_rq_values=[25],
        ),
    )
    with pysam.AlignmentFile(str(bam_path), 'wb', header=header) as out_bam:
        out_bam.write(read)
    pysam.index(str(bam_path))

    out_beds = {
        'footprint': str(tmp_path / 'out_nuc.bed'),
        'msp': str(tmp_path / 'out_msp.bed'),
        'tf': str(tmp_path / 'out_tf.bed'),
    }
    n_reads, n_feats = extract_tags_parallel(
        input_bam=str(bam_path),
        output_beds=out_beds,
        extract_types=['footprint', 'msp', 'tf'],
        n_cores=1,
        block_scores=True,
    )
    assert n_reads == 1
    assert n_feats['nucleosome'] == 2
    assert n_feats['msp'] == 2
    assert n_feats['tf'] == 2

    # Nucleosome: [5000, 5040) and [6540, 6560)
    with open(out_beds['footprint']) as f:
        cols, blocks, sizes = _parse_bed12(f.read())
    assert blocks == [(5000, 5040), (6540, 6560)]
    assert sizes == [40, 20]
    assert cols[12:15] == ['205,205', '10,10', '20,20']

    # MSP: [5030, 5040) and [6540, 6595) (spans 10I cleanly without extra split!)
    with open(out_beds['msp']) as f:
        cols, blocks, sizes = _parse_bed12(f.read())
    assert blocks == [(5030, 5040), (6540, 6595)]
    assert sizes == [10, 55]
    assert cols[12] == '0,0'

    # TF: [5030, 5040) and [6540, 6555) -> 25 bp total, NOT 1525 bp!
    with open(out_beds['tf']) as f:
        cols, blocks, sizes = _parse_bed12(f.read())
    assert blocks == [(5030, 5040), (6540, 6555)]
    assert sizes == [10, 15]
    assert cols[12:15] == ['190,190', '15,15', '25,25']
