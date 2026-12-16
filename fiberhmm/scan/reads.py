"""Source records for the orchestrator: read policy, record identity, unit emptiness and callable territory.

The fp and nfr modules keep their own loaders; this reader serves what the
orchestrator itself needs (empty units, callable territory, molecule-wide
outputs and annotation) and the full-alignment modules (peaks, nuc).
"""
from __future__ import annotations

import math

import copy
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .identity import molecule_id, record_sha256
from .types import Dataset, RecordRef, ScanUnit

DEFAULT_READ_POLICY = {
    'filters': {'min_mapq': 0, 'secondary': 'exclude', 'supplementary': 'include', 'duplicates': 'exclude', 'chimeras': 'exclude',
                'unmapped': 'exclude', 'strand': 'both',
                # FiberHMM 3.3.1: FiberBrowser's read-track filters (fiberhmm.scan.read_filters). At their defaults
                # they leave the resolved policy, so a default policy (and its scan key) is 3.3.0's.
                'min_footprints': 0, 'uncalled': 'include', 'min_fp_quality': 0, 'signal': {}, 'quality': [],
                # FiberHMM 3.3.2, opt-in: plain QC-fail records out, and duplicates out of the consensus loaders too
                'qcfail': 'include', 'consensus_duplicates': 'include',
                # FiberHMM 3.3.2, opt-in: Spanning reads only in the consensus loaders (records covering the region)
                'consensus_nonspanning': 'include',
                # FiberHMM 3.3.2, opt-in: FiberBrowser's Max gap ("Hide terminal gaps") as a read filter (bp; None: off)
                'max_terminal_gap': None},
    'caps': {'max_discovery_molecules': 0, 'max_quantification_molecules': 0, 'sample_seed': 1},
    'callable_min_molecules': 5,
}

_FILTER_CHOICES = {'secondary': ('exclude', 'include'), 'supplementary': ('include', 'exclude'),
                   'duplicates': ('exclude', 'include'), 'chimeras': ('exclude', 'include'), 'unmapped': ('exclude',), 'strand': ('both',),
                   'uncalled': ('include', 'exclude'), 'qcfail': ('include', 'exclude'),
                   'consensus_duplicates': ('include', 'exclude'), 'consensus_nonspanning': ('include', 'exclude')}


def resolve_read_policy(user: Optional[Mapping] = None) -> dict:
    """The default read policy updated with ``user`` (nested dicts merged); unknown keys are refused."""
    out = copy.deepcopy(DEFAULT_READ_POLICY)
    for key, value in (user or {}).items():
        if key in ('filters', 'caps'):
            unknown = set(value) - set(out[key])
            if unknown:
                raise ValueError(f'read_policy.{key}: unknown key(s) {", ".join(sorted(unknown))}')
            out[key].update(value)
        elif key == 'callable_min_molecules':
            out[key] = int(value)
        elif key == 'browser_compact_reads':
            out[key] = dict(value)
        else:
            raise ValueError(f'read_policy: unknown key {key!r}')
    for key, choices in _FILTER_CHOICES.items():
        if out['filters'][key] not in choices:
            raise ValueError(f'read_policy.filters.{key} must be one of {choices}')
    if out['filters']['consensus_duplicates'] == 'exclude' and out['filters']['duplicates'] == 'include':
        raise ValueError("read_policy.filters: consensus_duplicates 'exclude' contradicts duplicates 'include' (the "
                         "consensus loaders would drop the duplicates every other reader keeps)")
    if int(out['filters']['min_mapq']) < 0 or out['callable_min_molecules'] < 1:
        raise ValueError('read_policy: min_mapq must be >= 0 and callable_min_molecules >= 1')
    for k in out['caps']:
        if int(out['caps'][k]) < 0:
            raise ValueError(f'read_policy.caps.{k} must be >= 0')
    from .read_filters import FILTER_DEFAULTS, normalize_filters
    canonical = normalize_filters(out['filters'])
    for key in FILTER_DEFAULTS:
        if canonical[key] == FILTER_DEFAULTS[key]:
            out['filters'].pop(key, None)       # absent means default: the 3.3.0 policy, scan key and manifest
        else:
            out['filters'][key] = canonical[key]
    return out


_GATES: Dict[str, object] = {}


def record_gate(filters: Mapping, paths: Sequence[str] = ()):
    """The 3.3.1 filters of ``filters`` as a :class:`fiberhmm.scan.read_filters.RecordGate`, or None at their
    defaults. Cached per filters and paths (a gate caches per-file FIRE verdicts and header contexts)."""
    from .read_filters import FILTER_DEFAULTS, make_gate
    sub = {k: filters[k] for k in FILTER_DEFAULTS if k in filters}
    if not sub:
        return None
    import json
    import os

    def signature(p):
        try:
            st = os.stat(p)
            return [str(p), st.st_size, st.st_mtime_ns]
        except OSError:
            return [str(p)]
    # The files' signatures: a gate caches per-file FIRE verdicts and header lookups, which a replaced file voids.
    key = json.dumps([sub, [signature(p) for p in paths]], sort_keys=True, default=str)
    if key not in _GATES:
        if len(_GATES) > 16:
            _GATES.clear()
        _GATES[key] = make_gate(sub, paths)
    return _GATES[key]


def filters_active(filters: Mapping) -> bool:
    """Whether a read policy's read-track filters (3.3.1's keys and later) read records differently from the
    defaults: any of them other than the consensus-only keys off its default. FiberHMM 3.3.2's filtered-only
    behaviour (no-data calibration, filtering before deduplication, haplotypes, annotation) keys on this. The
    admission keys FiberHMM had before 3.3.1 (min_mapq, duplicates, secondary, supplementary, chimeras) do not
    count: alone they read records as 3.3.1 did, with 3.3.1's scan IDs."""
    filters = filters or {}
    from .read_filters import CONSENSUS_ONLY, FILTER_DEFAULTS
    return any(_off_default(filters, k, v) for k, v in FILTER_DEFAULTS.items() if k not in CONSENSUS_ONLY)


def _off_default(filters: Mapping, key: str, default) -> bool:
    """Whether ``filters[key]`` differs from its default (``max_terminal_gap`` 0 is off, as its default None)."""
    value = filters.get(key, default)
    if key == 'max_terminal_gap' and value == 0 and not isinstance(value, bool):
        value = None
    return value != default


def passes(read, filters: Mapping) -> bool:
    from fiberhmm.inference.chimeras import is_marked_chimera
    if is_marked_chimera(read) and filters.get('chimeras', 'exclude') == 'exclude':
        return False
    if read.is_unmapped:
        return False
    if read.is_secondary and filters.get('secondary', 'exclude') == 'exclude':
        return False
    if read.is_supplementary and filters.get('supplementary', 'include') == 'exclude':
        return False
    if read.is_duplicate and filters.get('duplicates', 'exclude') == 'exclude':
        return False
    if read.mapping_quality < int(filters.get('min_mapq', 0)):
        return False
    gate = _policy_gate(filters)
    return gate is None or gate.keeps(read)


_NEW_KEYS = ('min_footprints', 'uncalled', 'min_fp_quality', 'signal', 'quality', 'qcfail', 'consensus_duplicates',
             'consensus_nonspanning', 'max_terminal_gap')
_BY_ID: Dict[int, tuple] = {}


def _policy_gate(filters: Mapping):
    """``record_gate(filters)``, cached per filters object (``passes`` runs once per record)."""
    hit = _BY_ID.get(id(filters))
    if hit is not None and hit[0] is filters and hit[3] == tuple(filters) and (not hit[4] or hit[1] == _snapshot(filters)):
        return hit[2]
    has_new = any(k in filters for k in _NEW_KEYS)
    gate = record_gate(filters) if has_new else None
    if len(_BY_ID) > 64:
        _BY_ID.clear()
    _BY_ID[id(filters)] = (filters, _snapshot(filters) if has_new else None, gate, tuple(filters), has_new)
    return gate


def _snapshot(filters):
    return tuple(repr(filters.get(k)) for k in _NEW_KEYS)


def has_annotations(read) -> bool:
    """True when the record carries footprint-call evidence.

    An MA/Ma tag counts when it holds a nuc/msp/tf group (an m5C- or FIRE-only MA does not call
    footprints); legacy tags count under the array-pair rule: a valid, non-empty ns/nl or as/al pair.
    A scalar (Dorado's ``ns:i``), a string, an unpaired tag or empty arrays are not evidence."""
    from fiberhmm.io.legacy_tags import has_legacy_calls, ma_has_footprint_groups
    for tag in ('MA', 'Ma'):
        if read.has_tag(tag) and ma_has_footprint_groups(read.get_tag(tag)):
            return True
    return has_legacy_calls(read)


def iter_records(bam, chrom: str, start: int, end: int, filters: Mapping
                 ) -> Iterator[Tuple[object, str, int]]:
    """Records overlapping [start, end) that pass ``filters``, with (record_sha256, occurrence).

    Identical records share a position, so one fetch sees every copy and the
    occurrence equals the file-wide occurrence. The SHA-256 is computed lazily
    only for records that pass."""
    seen: Dict[str, int] = {}
    gate = _policy_gate(filters)
    transform = gate is not None          # normalize, then the quality gates (a no-op without them)
    path = _bam_path(bam) if transform else None
    for read in bam.fetch(chrom, max(0, start), end):
        if not passes(read, filters):
            continue
        sha = record_sha256(read)
        occ = seen.get(sha, 0)
        seen[sha] = occ + 1
        if transform:
            # Quality gates drop intervals the read track hides, after the MA the read track reads is chosen
            # (RecordGate.normalize); identity is the source record's (computed above).
            gate.transform(read, path)
        yield read, sha, occ


def _bam_path(bam):
    name = getattr(bam, 'filename', None)
    if isinstance(name, bytes):
        import os
        name = os.fsdecode(name)          # any valid file name (a POSIX name need not be UTF-8)
    return str(name) if name else None


def record_ref(read, dataset: Dataset, input_index: int, sha: str, occ: int, chrom: str,
               molecule: Optional[str] = None) -> RecordRef:
    return RecordRef(dataset.dataset_id, int(input_index), str(read.query_name), sha, int(occ), chrom,
                     int(read.reference_start), int(read.reference_end or read.reference_start),
                     molecule if molecule is not None else molecule_id([read.query_name]))


def unit_survey(datasets: Sequence[Dataset], unit: ScanUnit, read_policy: Mapping) -> dict:
    """Mapped records overlapping the unit span (any flags), and callable runs over its zone per dataset.

    callable: bases covered (aligned blocks) by at least ``callable_min_molecules``
    annotated records of the dataset."""
    from itertools import chain
    import numpy as np
    import pysam
    from fiberhmm.inference.chimeras import is_marked_chimera
    filters = read_policy['filters']
    gate = _policy_gate(filters)
    min_mol = int(read_policy['callable_min_molecules'])
    zone_start, zone_end = unit.zone_start, unit.zone_end
    zlen = zone_end - zone_start
    records = 0
    chimeras_skipped = 0
    callable_runs = {}
    # manifest units.max_terminal_gap_seen: FiberBrowser reuses the scan for a view whose Max gap is at least it
    gaps = GapSurvey(filters)
    for ds in datasets:
        delta = np.zeros(zlen + 1, dtype=np.int64)
        lefts, rights = [], []
        gaps.new_dataset(len(ds.paths))
        for file_index, path in enumerate(ds.paths):
            with pysam.AlignmentFile(path, 'rb') as bam:
                if unit.chrom not in bam.references:
                    continue
                for read in bam.fetch(unit.chrom, unit.start, unit.end):
                    if read.is_unmapped:
                        continue
                    gaps.add(read, file_index, path)
                    # Emptiness counts every mapped record, whatever the filters: a module may admit records
                    # the read policy leaves out (peaks with include_duplicates, say).
                    records += 1
                    if is_marked_chimera(read) and filters.get('chimeras', 'exclude') == 'exclude':
                        chimeras_skipped += 1
                    if not passes(read, filters) or not has_annotations(read):
                        continue
                    if gate is not None and gate.quality_emptied(read):
                        continue          # the nq gate removes every footprint: the read track measures nothing
                    # Aligned blocks lie within the alignment: one outside the zone adds nothing.
                    if read.reference_end is None or read.reference_end <= zone_start or read.reference_start >= zone_end:
                        continue
                    blocks = read.get_blocks()
                    if not blocks:
                        continue
                    ends = np.fromiter(chain.from_iterable(blocks), dtype=np.int64, count=2 * len(blocks)).reshape(-1, 2)
                    a = np.maximum(ends[:, 0], zone_start) - zone_start
                    b = np.minimum(ends[:, 1], zone_end) - zone_start
                    keep = b > a
                    lefts.append(a[keep])
                    rights.append(b[keep])
        if lefts:
            delta += np.bincount(np.concatenate(lefts), minlength=zlen + 1)
            delta -= np.bincount(np.concatenate(rights), minlength=zlen + 1)
        cov = np.cumsum(delta[:-1])
        ok = cov >= min_mol
        runs = []
        if ok.any():
            padded = np.concatenate([[False], ok, [False]]).astype(np.int8)
            d = np.diff(padded)
            for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                runs.append([int(a) + unit.zone_start, int(b) + unit.zone_start])
        callable_runs[ds.dataset_id] = runs
    return dict(records=records, callable=callable_runs, chimeras_skipped=chimeras_skipped,
                max_terminal_gap_seen=gaps.value)


class GapSurvey:
    """``max_terminal_gap_seen`` over the records given (``add``): the largest terminal gap among them, as
    ``max_terminal_gap`` measures it (``RecordGate.terminal_gap_measure``) at the policy's Min footprint quality, or
    None (not reusable) once one of them is a record every Max gap rejects, a record an active read filter would read
    otherwise than this scan (``gate_reads_differently``; only when the policy's own gate is inactive), or a record
    two files of one dataset both hold (a filtered scan replays each file's copy on its own). The records measured are
    those the read policy keeps, duplicates included (the consensus loaders read duplicates the policy leaves out)."""

    def __init__(self, filters: Mapping):
        from .read_filters import gate_reads_differently
        self._differs = gate_reads_differently
        self.gate = terminal_gap_gate(filters)
        policy_gate = _policy_gate(filters)
        self.plain = policy_gate is None or not policy_gate.active
        self.value: Optional[int] = 0
        self._admit = dict(filters, duplicates='include')
        self._files: Dict[tuple, int] = {}
        self._sigs: Dict[str, tuple] = {}
        self._multi = False

    def _signature(self, path) -> tuple:
        """The file's identity for the measure cache (a rewritten file is another file)."""
        sig = self._sigs.get(path)
        if sig is None:
            import os
            try:
                st = os.stat(path)
                sig = (str(path), st.st_size, st.st_mtime_ns)
            except OSError:
                sig = (str(path), None, None)
            self._sigs[path] = sig
        return sig

    def new_dataset(self, n_files: int) -> None:
        self._files = {}
        self._multi = n_files > 1

    def add(self, read, file_index: int = 0, path: Optional[str] = None) -> None:
        """Measure ``read`` (of ``path``, file ``file_index`` of the current dataset). A record overlapping several
        units is measured once per process (``path`` given): cached by file and alignment."""
        if self.value is None or read.is_unmapped or not passes(read, self._admit):
            return
        ident = (read.query_name, int(read.flag), int(read.reference_start), read.cigarstring)
        if self._multi and self._files.setdefault(ident, file_index) != file_index:
            self.value = None
            return
        key = (self._signature(path), self.gate.min_fp_quality, self.plain, read.reference_end,
               _record_digest(read)) + ident if path else None
        g = _MEASURES.get(key, _UNSEEN) if key else _UNSEEN
        if g is _UNSEEN:
            g = _DIFFERS if self.plain and self._differs(read) else \
                self.gate.terminal_gap_measure(self.gate._normalized_view(read))
            if key:
                if len(_MEASURES) > 500_000:
                    _MEASURES.clear()
                _MEASURES[key] = g
        if g is _DIFFERS or g == math.inf:
            self.value = None
        elif g is not None and g > self.value:
            self.value = int(g)


def _record_digest(read) -> bytes:
    """A digest of all the record's tags: records that share name, flag, position and CIGAR but carry other calls
    (a merged BAM) are measured on their own (Codex scan-reuse r1 H2)."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for tag, v, kind in read.get_tags(with_value_type=True):
        h.update(tag.encode())
        h.update(kind.encode())
        h.update(v.tobytes() if hasattr(v, 'tobytes') else repr(v).encode())
        h.update(b'\0')
    return h.digest()

_MEASURES: Dict[tuple, Any] = {}
_UNSEEN = object()
_DIFFERS = object()


def combine_gaps(values) -> Optional[int]:
    """``max_terminal_gap_seen`` of several sources: None when any is None (not reusable or not measured)."""
    out = 0
    for v in values:
        if v is None:
            return None
        out = max(out, int(v))
    return out


def terminal_gap_gate(filters: Mapping):
    """The gate that measures records' terminal gaps (``RecordGate.terminal_gap_measure``) at the read policy's
    effective Min footprint quality: FiberBrowser's Max gap rule, as ``max_terminal_gap`` applies it."""
    from .read_filters import RecordGate
    floor = gap_floor(filters)
    hit = _GAP_GATES.get(floor)
    if hit is None:
        hit = _GAP_GATES[floor] = RecordGate({'min_fp_quality': floor, 'max_terminal_gap': 1})
    return hit


def gap_floor(filters: Mapping) -> int:
    """The read policy's effective Min footprint quality (the floor ``max_terminal_gap_seen`` is measured at)."""
    from .read_filters import normalize_filters
    return int(normalize_filters({'min_fp_quality': filters.get('min_fp_quality', 0)})['min_fp_quality'])


_GAP_GATES: Dict[int, Any] = {}


def overlapping_records(datasets: Sequence[Dataset], unit: ScanUnit, read_policy: Mapping):
    """Every source record overlapping the unit's span that passes the read policy:
    (dataset, input_index, read, sha, occ)."""
    import pysam
    filters = read_policy['filters']
    for ds in datasets:
        for i, path in enumerate(ds.paths):
            with pysam.AlignmentFile(path, 'rb') as bam:
                if unit.chrom not in bam.references:
                    continue
                for read, sha, occ in iter_records(bam, unit.chrom, unit.start, unit.end, filters):
                    yield ds, i, read, sha, occ


def owned_records(datasets: Sequence[Dataset], unit: ScanUnit, index, read_policy: Mapping):
    """Every source record whose molecule-wide outputs this unit owns: (dataset, input_index, read, sha, occ)."""
    import pysam
    filters = read_policy['filters']
    for ds in datasets:
        for i, path in enumerate(ds.paths):
            with pysam.AlignmentFile(path, 'rb') as bam:
                if unit.chrom not in bam.references:
                    continue
                for read, sha, occ in iter_records(bam, unit.chrom, unit.start, unit.end, filters):
                    end = int(read.reference_end or read.reference_start + 1)
                    owner = index.owner_of_record(unit.chrom, int(read.reference_start), end)
                    if owner is not None and owner.unit_id == unit.unit_id:
                        yield ds, i, read, sha, occ
