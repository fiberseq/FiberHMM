"""Shared BAM preparation for CLI and FiberBrowser consensus."""
from collections import Counter, defaultdict
from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
HARMONIZATION_MODE='call_harmonization'
STAGED_MODE='staged_native_families'
RECALLER_MODE='lattice_recaller'
# The lattice recaller consumes exactly the staged engine's native-replay payload.
STAGED_LIKE=(STAGED_MODE,RECALLER_MODE)


def loader_runtime():
    from fiberhmm.core.model_io import load_model_with_metadata
    from fiberhmm.inference.strand_rescue import PRESETS, collapse_amplified_reads, load_region_evidence, resolve_resource_path
    from fiberhmm.inference.tf_recaller import build_llr_tables
    return dict(PRESETS=PRESETS, collapse=collapse_amplified_reads, load_bam=load_region_evidence,
                resolve_resource=resolve_resource_path, load_model=load_model_with_metadata, build_llr=build_llr_tables)


def _flatten_paths(value):
    return [str(value)] if isinstance(value,(str,Path)) else [str(p) for p in value]


def _resolve_bam_fetch_region(path, chrom, start, end):
    import pysam
    with pysam.AlignmentFile(path,'rb') as bam:
        lengths=dict(zip(bam.references,bam.lengths))
    variants=[chrom, chrom[3:] if chrom.startswith('chr') else 'chr'+chrom]
    base=chrom[3:] if chrom.startswith('chr') else chrom
    romans=['I','II','III','IV','V','VI','VII','VIII','IX','X','XI','XII','XIII','XIV','XV','XVI','XVII','XVIII','XIX','XX']
    if base.isdigit() and 1<=int(base)<=20:
        roman=romans[int(base)-1];variants += [roman,'chr'+roman]
    if base.lower() in ('m','mt','mito','mitochondria','mitochondrion'): variants += ['M','MT','chrM','chrMT','chrMito']
    actual=next((c for c in variants if c in lengths),None)
    if actual is None: raise ValueError(f'{path}: chromosome {chrom!r} is absent')
    lo,hi=max(0,start),min(end,lengths[actual])
    if hi<=lo: raise ValueError('Window does not intersect the BAM chromosome')
    return actual,lo,hi,lengths[actual]


def _chemistry_runtime(runtime, chemistry, **unused):
    preset=runtime['PRESETS'].get(chemistry)
    if chemistry=='hia5-pacbio': preset=dict(model='fiberhmm/models/hia5_pacbio.json',strand_mode='alignment',prob_threshold=125)
    if preset is None: raise ValueError(f'Unsupported consensus chemistry {chemistry!r}; supported: ddda, dddb, hia5-pacbio, hia5-nanopore')
    model,context,mode=runtime['load_model'](runtime['resolve_resource'](preset['model']))
    hit,miss=runtime['build_llr'](model)
    return preset,model,context,mode,hit,miss


def evidence_pad(options):
    """input.evidence_pad_bp as a pad in bp, or None for whole-read evidence (-1)."""
    pad=int(getattr(options['input'],'evidence_pad_bp',-1))
    return None if pad<0 else pad


def _load_dataset_evidence(state, dsid, chemistry, *, chrom, evidence_start, evidence_end,
                           runtime, minimum_mapq, legacy_annotation_frame=None, read_names=None, decode_cache=None, alignment_cache=None,
                           pad=None, record_gate=None, **unused):
    ds=state.get_dataset(dsid)
    preset,model,context,mode,hit,miss=_chemistry_runtime(runtime,chemistry)
    reads=[]; files=[]
    for i,path in enumerate(ds.paths):
        cached = decode_cache.get(i) if decode_cache is not None else None
        pending = read_names - cached['names'] if cached else read_names
        if cached and not pending:
            reads.extend(copy(read) for read in cached['reads']); files.append(deepcopy(cached['diagnostics']))
            continue
        actual,lo,hi,length=_resolve_bam_fetch_region(path,chrom,evidence_start,evidence_end)
        diagnostics=dict(requested_chrom=chrom,bam_chrom=actual,fetch_start=lo,fetch_end=hi)
        if read_names is not None:diagnostics['decoded_channels']={}
        loaded=runtime['load_bam'](path,actual,lo,hi,strand_mode=preset['strand_mode'],mode=mode,
            context_size=context,prob_threshold=preset.get('prob_threshold'),llr_hit=hit,llr_miss=miss,
            min_mapq=minimum_mapq,tf_layer='tf',nuc_layer='nuc',max_reads=0,input_index=i,ma_annotation_frame='auto',
            load_diagnostics=diagnostics,**({'alignment_cache':alignment_cache.setdefault(i,{})} if alignment_cache is not None else {}),
            **({'evidence_pad':pad} if pad is not None else {}),
            **({'record_gate':record_gate} if record_gate is not None else {}),
            **({'required_read_names':pending,'sampling_counts':diagnostics['decoded_channels']} if read_names is not None else {}),**({'legacy_annotation_frame':legacy_annotation_frame} if legacy_annotation_frame is not None else {}))
        if cached:
            diagnostics = dict(cached['diagnostics'], **diagnostics)
            loaded = sorted(cached['reads'] + loaded, key=lambda r: r.input_record_ordinal)
            counts = Counter(cached['diagnostics']['decoded_channels'])
            counts.update(diagnostics['decoded_channels']); diagnostics['decoded_channels'] = dict(counts)
            diagnostics['eligible_read_count'] = len(loaded)
            diagnostics['required_read_name_count'] = len(read_names)
            diagnostics['read_name_excluded_count'] = max(0, diagnostics['read_name_excluded_count'] -
                                                        sum(cached['diagnostics']['decoded_channels'].values()))
        if decode_cache is not None:
            decode_cache[i] = dict(names=set(read_names), reads=loaded, diagnostics=diagnostics)
            # Collapse and library names change attributes, not decoded arrays or interval calls.
            loaded = [copy(read) for read in loaded]
        reads.extend(loaded)
        files.append(diagnostics)
    return reads,model,preset,dict(source_type='bam',evidence_reads=len(reads),files=files)


def _replay_changes(before, unit):
    """Cache only replay's replacements; the next tranche rebuilds the original evidence.

    Replay replaces top-level fields, except provenance, which m5C conditioning
    edits in place. Copy that small ledger too. Source members belong to each
    tranche's collapse and must never come from the replay cache.
    """
    changes = {k: v for k, v in unit.items()
               if k != 'source_members' and (k == 'provenance' or k not in before or v is not before[k])}
    return deepcopy(changes), tuple(k for k in before if k not in unit)


def _dataset_chemistry(item, paths):
    """(profile, header records) for one dataset; raises ChemistryResolutionError."""
    from fiberhmm.io.bam_header import (CONSENSUS_CHEMISTRY_PROFILES, ChemistryResolutionError,
        bam_chemistry_profile as _bam_chemistry, resolve_bam_chemistry as _resolve_chemistry)
    if not item.get('chemistry') and any(_bam_chemistry(Path(p))[0] is None for p in paths):
        raise ChemistryResolutionError('Every BAM needs chemistry metadata or an explicit dataset chemistry: '+item['dataset_id']+
            '; the header declares none, or enzyme=custom (a custom -m without --enzyme). Pass --chemistry ('+
            ', '.join(CONSENSUS_CHEMISTRY_PROFILES)+') or a dataset chemistry')
    return _resolve_chemistry([Path(p) for p in paths],item.get('chemistry'))


def check_dataset_chemistries(datasets):
    """Resolve every dataset's chemistry from its BAM headers before any work starts.

    Raises ChemistryResolutionError (missing/unsupported/conflicting chemistry)
    or OSError (unreadable BAM), which the command-line tools report as
    one-line errors."""
    for item in datasets:
        paths=_flatten_paths(item.get('paths') or [])
        if paths:  # an empty dataset is reported by load_bam_payload
            _dataset_chemistry(item,paths)


def load_bam_payload(datasets, region, options=None, progress=None, *, loader_sampling=None, read_names=None,
                     unit_hook=None, dataset_ordinals=None, record_gate=None):
    """datasets: [{dataset_id, paths, chemistry?}]; metadata conflicts are errors.

    loader_sampling is an internal phase-policy override (cap, seed, mode,
    optional margin), used by NFR and quantification-only frozen transfer.
    unit_hook(unit) -> unit: applied to every evidence unit as soon as native replay no longer needs its full
    fields (fiberhmm-nfr drops the lattice fields it never reads, which bounds memory). dataset_ordinals
    {dataset_id: ordinal}: the ordinal a dataset's unit_ids name, for loading the datasets of one run separately
    (default: its position in ``datasets``). record_gate: fiberhmm-scan's read-policy filters
    (``fiberhmm.scan.read_filters.RecordGate``): records it does not keep are not loaded, and its quality gates
    apply to the records that are (after their identity is taken).
    """
    from .parameters import parse_options
    options=options or parse_options({'cr':{'engine':STAGED_MODE}})
    if record_gate is not None and hasattr(record_gate,'with_span'):
        # consensus_nonspanning: records must cover the loaded region (a no-op at the key's default)
        record_gate=record_gate.with_span(region['start'],region['end'])
    if options['cr'].engine not in STAGED_LIKE:
        raise ValueError('Shared BAM preparation requires staged_native_families or lattice_recaller options')
    rows={};chemistry_records={}
    for item in datasets:
        dsid=item['dataset_id']
        if dsid in rows: raise ValueError('Duplicate dataset ID: '+dsid)
        paths=_flatten_paths(item['paths'])
        if not paths: raise ValueError('Dataset has no BAM paths: '+dsid)
        chemistry,metadata=_dataset_chemistry(item,paths)
        chemistry_records[dsid]=dict(requested_chemistry=item.get('chemistry'),files=metadata)
        rows[dsid]=SimpleNamespace(paths=paths,path=paths[0],label=dsid,data_type='bam',
            family_scan_chemistry=chemistry,available_layers={})
    state=SimpleNamespace(get_dataset=rows.get)
    if read_names is not None:
        # Caller-chosen names {dataset: names} (pooled_sampling): decode only those, no per-window sampling.
        result=_load_payload_once(state,dict(region,dataset_ids=list(rows),_read_names={k:set(read_names.get(k,()))
                                  for k in rows},**({'_record_gate':record_gate} if record_gate is not None else {})),
                                  options,progress or (lambda *a:None))
    else:
        request=dict(region,dataset_ids=list(rows))
        if unit_hook is not None:request['_unit_hook']=unit_hook
        if dataset_ordinals is not None:request['_dataset_ordinals']=dict(dataset_ordinals)
        if record_gate is not None:request['_record_gate']=record_gate
        result=_load_payload(state,request,options,progress or (lambda *a:None),
                             loader_sampling=loader_sampling)
    result['input_files']=[dict(dataset_id=k,path=str(Path(p).resolve()),size=Path(p).stat().st_size,
        mtime_ns=Path(p).stat().st_mtime_ns) for k,ds in rows.items() for p in ds.paths]
    for source in result['strata']: source['model_manifest']['chemistry_resolution']=chemistry_records[source['dataset_id']]
    if record_gate is not None and record_gate.receipt():
        # The read-policy filters the evidence was loaded under (only when there are any: unfiltered evidence keeps
        # 3.3.1's manifest). check_saved_evidence refuses to reuse it under other filters.
        receipt=record_gate.receipt()
        for source in result['strata']: source['model_manifest']['read_filters']=deepcopy(receipt)
    return result


def _prefix_library(read, dataset_id: str) -> None:
    original = str(read.library_id or "")
    read.library_id = f"browser:{dataset_id}:{original}"
    read._browser_dataset_id = dataset_id
    read._browser_original_library_id = original


def _projection_member_key(read) -> tuple:
    """A retained alignment is not identified by QNAME/strand alone."""
    return (*read.molecule_id, str(getattr(read, 'record_sha256', '') or ''),
        int(getattr(read, 'alignment_occurrence', 0)), int(getattr(read, 'input_index', 0)),
        int(read.ref_start), int(read.ref_end))


def _projection_members(raw_reads: list, retained_reads: list, *, exact_records=False) -> dict[tuple, list[dict]]:
    clusters: dict[str, list] = defaultdict(list)
    for read in raw_reads:
        cluster = getattr(read, "amplification_family_id", None)
        if cluster:
            clusters[str(cluster)].append(read)
    result = {}
    for read in retained_reads:
        cluster = getattr(read, "amplification_family_id", None)
        members = clusters.get(str(cluster), ()) if cluster else (read,)
        key = _projection_member_key(read) if exact_records else read.molecule_id
        result[key] = [
            {
                "dataset_id": str(getattr(member, "_browser_dataset_id", "")),
                "read_name": str(member.name),
                "strand": str(member.strand),
            }
            for member in members
        ]
        if exact_records:
            for output, member in zip(result[key], members):
                output.update(library_id=str(getattr(member, '_browser_original_library_id', member.library_id) or ''),
                    reference_start=int(member.ref_start), reference_end=int(member.ref_end))
                if getattr(member, 'record_sha256', None):
                    output.update(record_sha256=str(member.record_sha256),
                        alignment_occurrence=int(member.alignment_occurrence),
                        alignment_orientation='reverse' if int(member.alignment_flag) & 16 else 'forward')
    return result


# Largest fraction of a dataset's molecules that may be excluded for a per-molecule
# Hia5 recall inconsistency before the load fails instead (systematic, not one bad read).
MAXIMUM_RECALL_EXCLUDED_FRACTION = .01


def _exclude_recall_failures(units, excluded, label, diagnostics):
    """Drop molecules whose Hia5 recall hit a per-molecule inconsistency.

    ``excluded`` maps id(unit) to its receipt. Returns the kept units and the
    diagnostics with the receipts; fails when the failures are systematic."""
    if not excluded:
        return units,diagnostics
    # One bad molecule is tolerated even in a small window; more than 1% is systematic.
    if len(excluded)>max(1,MAXIMUM_RECALL_EXCLUDED_FRACTION*len(units)):
        raise ValueError(f'{label}: Hia5 nucleosome recall failed on {len(excluded)} of {len(units)} molecules, '
            f'more than {MAXIMUM_RECALL_EXCLUDED_FRACTION:.0%}; first: {next(iter(excluded.values()))["reason"]}. '
            'Check the input annotations or disable families.recall_hia5_nucleosomes')
    kept=[u for u in units if id(u) not in excluded]
    return kept,dict(diagnostics,hia5_recall_excluded=sorted(excluded.values(),key=lambda r:r['unit_id']))


def _calls_lattice_mask(ds):
    """The DAF run mask the BAM's existing native calls were decoded with.

    Read from the last FiberHMM @PG record that declares ``daf_run_mask=``;
    BAMs called before the option existed were unmasked."""
    import re
    import pysam
    found = None
    if getattr(ds, 'data_type', 'bam') != 'bam':
        return 0, 'keep-one'
    for path in _flatten_paths(getattr(ds, 'paths', None) or getattr(ds, 'path', None) or []):
        try:
            with pysam.AlignmentFile(path, 'rb', check_sq=False) as bam:
                programs = bam.header.to_dict().get('PG', [])
        except (OSError, ValueError):
            continue
        for program in programs:
            match = re.search(r'daf_run_mask=(?:>=(\d+)/([a-z-]+)|off)', str(program.get('DS', '')))
            if match:
                found = (int(match.group(1)), match.group(2)) if match.group(1) else (0, 'keep-one')
    return found or (0, 'keep-one')


def _dataset_daf_run_mask(chemistry, options, label, ds=None):
    """(min_run_length, policy) for one dataset's lattices and native calls.

    With native replay (the default) the chemistry default applies (DddA
    keep-one on runs >= 2) unless one was requested explicitly. Without replay
    the BAM's own calls are used, so the lattice follows the mask they were
    decoded with (from @PG); an explicit request that contradicts it fails."""
    from fiberhmm.core.bam_reader import (daf_run_mask_explicit, daf_run_mask_min_length,
                                          daf_run_mask_policy, default_daf_run_mask)
    if chemistry not in ('ddda','dddb'):
        return 0,'keep-one'
    requested=(daf_run_mask_min_length(),daf_run_mask_policy()) if daf_run_mask_explicit() else None
    if options['input'].correct_native:
        return requested or default_daf_run_mask(chemistry)
    calls=_calls_lattice_mask(ds) if ds is not None else (0,'keep-one')
    if requested is not None and requested[0]!=calls[0]:
        raise ValueError(f'{label}: the requested DAF run mask differs from the lattice the BAM calls were '
                         f'decoded with ({"off" if not calls[0] else ">="+str(calls[0])}); enable native replay '
                         '(input.correct_native) or request the matching mask.')
    return calls


def dataset_preparations(payload):
    """``(dataset_id, chemistry, model_manifest)`` of every BAM preparation behind ``payload``.

    One per stratum; pooled CL-CR evidence adds one per window and dataset
    (``pooling.window_preparation``), since its strata keep only the first
    window's manifest."""
    strata = list(payload.get('strata') or ())
    chemistry = {s.get('dataset_id'): s.get('chemistry') for s in strata}
    rows = [(s.get('dataset_id'), s.get('chemistry'), s.get('model_manifest') or {}) for s in strata]
    for item in (payload.get('pooling') or {}).get('window_preparation') or ():
        rows.append((item.get('dataset_id'), chemistry.get(item.get('dataset_id')), item.get('model') or {}))
    return rows


def ddda_cpg_mask_explicit(input_options):
    """Whether the run states the DddA CpG mask itself, so BAM records are not
    consulted: ``input.use_m5c`` on/off, ``ddda_m5c_correction=false``, or a
    non-default ``ddda_cpg_mask_policy`` (as ``--cpg-mask-policy`` on the
    command-line tools)."""
    from fiberhmm.inference.tf_recaller import CPG_MASK_POLICIES
    return (getattr(input_options, 'use_m5c', 'auto') != 'auto' or not input_options.ddda_m5c_correction
            or input_options.ddda_cpg_mask_policy != CPG_MASK_POLICIES[0])


def resolve_ddda_cpg_policy(input_options, recorded=()):
    """The DddA CpG mask of one dataset: ``'off'`` or the mask policy name.

    ``input.use_m5c`` ``on``/``off`` (``--use-m5c``/``--no-use-m5c``),
    ``input.ddda_m5c_correction=false`` and a non-default
    ``input.ddda_cpg_mask_policy`` are explicit and win. ``auto`` (the
    default) is ``input.ddda_cpg_mask_policy`` unless ``recorded`` (the
    :func:`fiberhmm.nuc.records.recorded_cpg_mask` value of each of the
    dataset's BAMs) says every file's calls were made with the mask off; files
    that disagree, or one file whose merged caller histories disagree
    (``'mixed'``), must be given an explicit setting."""
    if ddda_cpg_mask_explicit(input_options):
        if getattr(input_options, 'use_m5c', 'auto') == 'off' or not input_options.ddda_m5c_correction:
            return 'off'
        return input_options.ddda_cpg_mask_policy
    from fiberhmm.nuc.records import CPG_MASK_MIXED
    offs = {value == 'off' for value in recorded if value != CPG_MASK_MIXED}
    if offs == {True, False} or CPG_MASK_MIXED in recorded:
        raise ValueError('its BAMs (or the caller histories merged into one BAM) were called with and without '
                         'the DddA CpG mask (fiberhmm-call --no-use-m5c); '
                         'set --use-m5c or --no-use-m5c (input.use_m5c) explicitly, or load them as separate datasets')
    if offs == {True}:
        return 'off'
    return input_options.ddda_cpg_mask_policy


def _recorded_cpg_masks(ds):
    """recorded_cpg_mask of each BAM of a dataset (empty for non-BAM data)."""
    if getattr(ds, 'data_type', 'bam') != 'bam':
        return ()
    import pysam
    from fiberhmm.nuc.records import recorded_cpg_mask
    out = []
    for path in _flatten_paths(getattr(ds, 'paths', None) or ds.path):
        with pysam.AlignmentFile(path, 'rb', check_sq=False) as bam:
            out.append(recorded_cpg_mask(bam.header))
    return tuple(out)


# DAF evidence order of the BAM loader since FiberHMM 3.3.0: R/Y codes in SEQ,
# then the reference comparison (MD, else the FASTA), then MM/ML-native calls,
# as fiberhmm-call reads them. Recorded in DddA/DddB manifests; earlier
# loaders read MM/ML before MD and recorded nothing.
DAF_EVIDENCE_ORDER = 'ry,md,mm'


def check_saved_evidence(payload, options, record_gate=None):
    """Refuse saved evidence prepared under other replay policies than this run's.

    Evidence (``--evidence``, ``--resume``, transfer) carries lattices and
    native calls that were already conditioned. DddA CpG handling must be the
    one this run asks for (the production mask, ``model_manifest.cpg_mask_policy``),
    and the Hia5 Nanopore replay must have used the nucleosome policy the
    calls were made with: ``call_nuc_recall_policy`` when the manifest
    records one (a topology call), else the policy fiberhmm-call's default
    resolves to for Nanopore (``resolve_nuc_recall_policy``).
    Evidence written before FiberHMM 3.3.0 records no CpG policy (it used the
    methylated-only rule); reload it from the BAMs. Unrecorded Hia5 replay
    policies were conservative, which is still fiberhmm-call's default.
    Evidence loaded under read-policy filters (``model_manifest.read_filters``, FiberHMM 3.3.2) must be reused
    under the same filters (``record_gate``; the CLIs pass none, so they refuse it).
    DddB evidence must record the DAF evidence order (``daf_evidence_order``,
    :data:`DAF_EVIDENCE_ORDER`); before 3.3.0 the loader read MM/ML before MD.
    Strata without the BAM loader's receipt (``model_manifest`` with the
    emission digest; hand-built payloads) are taken as given."""
    from fiberhmm.inference.fused_stages import resolve_nuc_recall_policy
    explicit = ddda_cpg_mask_explicit(options['input'])
    seen = None
    expected_filters = record_gate.receipt() if record_gate is not None else None
    for label, chemistry, manifest in dataset_preparations(payload):
        recorded_filters = manifest.get('read_filters') or None
        if recorded_filters != (expected_filters or None):
            # Evidence loaded under read-policy filters (fiberhmm-scan, FiberBrowser, load_bam_payload's record_gate)
            # is another population: never reuse it unfiltered, or under other filters.
            raise ValueError(f'{label}: saved evidence was loaded under read filters '
                f'{json.dumps(recorded_filters, sort_keys=True) if recorded_filters else "none"}, this run reads '
                f'{json.dumps(expected_filters, sort_keys=True) if expected_filters else "none"}. Reload the evidence '
                'from the BAMs (the fiberhmm-consensus CLI takes no read filters: use fiberhmm-scan or the Python API).')
        if 'emissions_sha256' not in manifest:
            continue
        if chemistry == 'ddda':
            recorded = manifest.get('cpg_mask_policy')
            expected = resolve_ddda_cpg_policy(options['input'])
            # auto also accepts evidence whose BAMs recorded --no-use-m5c (prepared with the mask off)
            accepted = {expected} if explicit else {expected, 'off'}
            if recorded not in accepted:
                raise ValueError(f'{label}: saved DddA evidence was prepared with CpG policy '
                    f'{recorded or "unrecorded (FiberHMM before 3.3.0: methylated-only)"}, this run asks for {expected}. '
                    'Reload the evidence from the BAMs (or set input.ddda_cpg_mask_policy / input.use_m5c to match).')
            if seen is not None and recorded != seen:
                raise ValueError(f'{label}: saved DddA evidence mixes CpG policies ({seen} and {recorded}); '
                    'one run uses one DddA CpG mask. Reload the evidence from the BAMs.')
            seen = recorded
        if chemistry == 'hia5-nanopore' and manifest.get('upstream_nuc_tf_recall'):
            recorded = (manifest.get('upstream_nuc_tf_settings') or {}).get('nuc_recall_policy') or 'conservative'
            expected = manifest.get('call_nuc_recall_policy') or resolve_nuc_recall_policy('auto', 'nanopore-fiber')
            if recorded != expected:
                raise ValueError(f'{label}: saved Hia5 Nanopore evidence was replayed with the {recorded} '
                    f'nucleosome policy, not the {expected} policy its calls use. '
                    'Reload the evidence from the BAMs.')
        if chemistry == 'dddb' and manifest.get('daf_evidence_order') != DAF_EVIDENCE_ORDER:
            # DddA evidence from before 3.3.0 is already refused by its CpG policy.
            raise ValueError(f'{label}: saved DddB evidence was prepared before FiberHMM 3.3.0, '
                'which read DAF evidence in another order (MM/ML before MD); '
                'recompute the evidence from the BAMs.')


def _load_payload(state,request,options,progress, *, loader_sampling=None):
    from .loader_sampling import load_sampled, policy
    sampling = loader_sampling if loader_sampling is not None else policy(options)
    if sampling and sampling['cap'] and all(getattr(state.get_dataset(ds), 'data_type', 'bam') == 'bam'
                                            for ds in request['dataset_ids']):
        return load_sampled(state, request, options, progress, sampling, _load_payload_once)
    return _load_payload_once(state, request, options, progress)


def _load_payload_once(state,request,options,progress):
    """Decode only the requested names, then collapse and replay retained alignments."""
    from fiberhmm.inference.consensus.adapter import evidence_unit,replay_alignment,condition_unit_on_m5c
    from fiberhmm.inference.tf_recaller import ENZYME_PRESETS
    runtime=loader_runtime();strata=[];start,end=request['start'],request['end'];chrom=request['chrom']
    from .snp_mask import read_mask
    from fiberhmm.inference.engine import daf_snp_mask_scope
    snp_mask,snp_receipt=read_mask(options['input'].daf_snp_mask)
    unit_hook=request.get('_unit_hook')
    run_cpg_policy=None
    for ordinal,dsid in enumerate(request['dataset_ids']):
        ordinal=request.get('_dataset_ordinals',{}).get(dsid,ordinal)
        ds=state.get_dataset(dsid)
        chemistry=request.get('chemistry_overrides',{}).get(dsid) or getattr(ds,'family_scan_chemistry',None)
        if chemistry not in ('ddda','dddb','hia5-pacbio','hia5-nanopore'):
            raise ValueError(f'{ds.label}: choose a datatype in the Footprint panel; guessing the opportunity model is unsafe')
        # DAF run mask per dataset: the chemistry default (DddA keep-one on runs
        # >= 2) unless the caller configured one explicitly. Scoped, so mixed
        # DddA/DddB loads and concurrent Browser jobs cannot leak into each other.
        mask=_dataset_daf_run_mask(chemistry,options,ds.label,ds)
        cpg_policy=None
        if chemistry=='ddda':
            # The DddA CpG mask: explicit input.use_m5c, else what the BAMs' calls recorded (--no-use-m5c = off).
            # One policy per run: classes are pooled across datasets.
            cpg_explicit=ddda_cpg_mask_explicit(options['input'])
            try:cpg_policy=resolve_ddda_cpg_policy(options['input'],() if cpg_explicit else _recorded_cpg_masks(ds))
            except ValueError as error:raise ValueError(f'{ds.label}: {error}') from None
            if cpg_policy=='off' and not cpg_explicit:
                from fiberhmm.inference.consensus.progress import report
                report(progress,'loading',f'{ds.label}: DddA CpG mask off, as recorded by the run that made its calls '
                       '(--no-use-m5c); pass --use-m5c to mask CpGs',dataset_id=dsid)
            if run_cpg_policy is not None and cpg_policy!=run_cpg_policy:
                raise ValueError(f'{ds.label}: its BAMs record a different DddA CpG mask ({cpg_policy}) than another dataset '
                    f'of this run ({run_cpg_policy}); one run uses one mask. Set --use-m5c or --no-use-m5c (input.use_m5c) explicitly.')
            run_cpg_policy=cpg_policy
        use_m5c=cpg_policy not in (None,'off')
        from fiberhmm.core.bam_reader import daf_run_mask_scope
        if snp_receipt and chemistry in ('ddda','dddb') and not options['input'].correct_native:
            raise ValueError('DAF SNP masking requires input.correct_native=true so discovery calls and scoring use the same observations')
        with daf_run_mask_scope(*mask), daf_snp_mask_scope(snp_mask if chemistry in ('ddda','dddb') else {}):
            from fiberhmm.inference.consensus.progress import report
            report(progress,'loading',f'{ds.label}: loading '+('sampled' if '_read_names' in request else 'all')+f' regional observations ({chemistry})',dataset_id=dsid)
            reads,model,preset,diagnostics=_load_dataset_evidence(state,dsid,chemistry,chrom=chrom,
                evidence_start=start,evidence_end=end,maximum_reads=0,runtime=runtime,
                read_names=request.get('_read_names',{}).get(dsid),
                decode_cache=request.get('_decode_cache',{}).get(dsid),
                alignment_cache=(request.get('_alignment_cache',{}).get(dsid) if options['input'].correct_native
                                 or use_m5c else None),
                allow_population=True,require_nucleosomes=False,tf_layer='tf',minimum_mapq=options['input'].minimum_mapq,
                pad=evidence_pad(options),record_gate=request.get('_record_gate'),
                **({'legacy_annotation_frame':options['input'].legacy_hia5_annotation_frame} if chemistry.startswith('hia5') and options['cr'].engine in (HARMONIZATION_MODE,*STAGED_LIKE) else {}))
            if any(read.pair_partner for read in reads):
                raise ValueError('Paired source reads are not independent molecules. Run fiberhmm-pair (pair -> merge -> recall) before population consensus; if pairs failed to merge, --pairs-only excludes those unresolved pairs.')
            for read in reads:_prefix_library(read,dsid)
            if chemistry in ('ddda','dddb'):
                end_diff=options['input'].molecule_max_end_diff_bp
                representatives,collapse=runtime['collapse'](reads,min_jaccard=options['input'].molecule_min_jaccard,
                    min_deam=options['input'].molecule_min_deam,**({'max_end_diff':end_diff} if end_diff>=0 else {}))
            else:
                representatives=reads;collapse=dict(raw_reads=len(reads),analyzed_molecules=len(reads),duplicate_reads_collapsed=0)
            projections=_projection_members(reads,representatives,exact_records=True)
            # unit_id names the dataset by its ordinal in this run and the file by its index in the dataset's paths,
            # never by label or path: the same BAM bytes must give the same classes from any location.
            # m5C conditioning reads and edits the lattice fields during replay: such units take the hook after it
            early_hook=unit_hook if unit_hook is not None and not use_m5c else (lambda unit:unit)
            units=[early_hook(evidence_unit(read,model,dsid,projections.get(_projection_member_key(read),[]),start,end,dataset_ordinal=ordinal))
                   for read in representatives]
            if use_m5c and ds.data_type!='bam' and ds.available_layers.get('ddda_mcg'):
                raise ValueError('Tagged DddA mCG conditioning currently needs BAM query coordinates; use BAM or explicitly disable that input option')
            minimum_llr=None
            if options['input'].correct_native or (use_m5c and ds.data_type=='bam'):
                if ds.data_type!='bam':raise ValueError(f'{ds.label}: actual-query decoder replay requires BAM; disable native replay to use existing BigBed TF calls')
                import pysam
                lookup=defaultdict(list);recall_excluded={}
                replayed=request.get('_replay_cache',{}).get(dsid)
                before_replay={}
                # Under read-policy filters, (file, record SHA-256): identical records of two files are distinct
                # evidence, and the file decides the transform the replay must repeat. Without filters, the record
                # SHA-256 alone, as in 3.3.1 (default evidence is unchanged).
                per_file=request.get('_record_gate') is not None and bool(request['_record_gate'].receipt())
                def replay_key(index,sha):
                    return (int(index or 0) if per_file else 0,str(sha))
                for read,unit in zip(representatives,units):
                    if replayed is not None and unit['unit_id'] in replayed:
                        changes,removed=replayed[unit['unit_id']]
                        if changes is None:
                            # an earlier tranche excluded this molecule's recall (its alignment is gone): again
                            recall_excluded[id(unit)]=dict(removed)
                            continue
                        unit.update(deepcopy(changes))
                        for key in removed:unit.pop(key,None)
                    else:
                        if replayed is not None:before_replay[unit['unit_id']]=dict(unit)
                        lookup[replay_key(getattr(read,'input_index',0),read.record_sha256)].append((read,unit))
                replay_names={r.name for matches in lookup.values() for r, _ in matches} if replayed is not None else None
                found=set()
                _,_,context_size,mode,_,_=_chemistry_runtime(runtime,chemistry,allow_population=True)
                enzyme='hia5' if chemistry.startswith('hia5') else chemistry
                topology_replay=False;dataset_call_policy=None
                minimum_llr=getattr(options['input'],chemistry.replace('-','_')+'_minimum_llr')
                if minimum_llr<0:minimum_llr=ENZYME_PRESETS[enzyme]['min_llr']
                alignment_cache=request.get('_alignment_cache',{}).get(dsid)
                for input_index,path in enumerate(_flatten_paths(getattr(ds,'paths',None) or ds.path)):
                    actual,lo,hi,_=_resolve_bam_fetch_region(path,chrom,start,end)
                    with pysam.AlignmentFile(path,'rb') as bam:
                        # 'disabled' legacy tags that fibertools wrote are molecular
                        # (resolve_disabled_legacy_frame); only reads without MA/Ma use it.
                        legacy_frame=options['input'].legacy_hia5_annotation_frame
                        if legacy_frame=='disabled':
                            from fiberhmm.io.annotation_frame import resolve_disabled_legacy_frame
                            legacy_frame=(resolve_disabled_legacy_frame(bam.header) or ('disabled',))[0]
                        from fiberhmm.inference.consensus.adapter import called_circular
                        circular_calls=called_circular(bam.header)
                        # The Hia5 replay re-calls nucleosomes with the policy the BAM's
                        # calls were made with (auto: conservative when none is recorded).
                        from fiberhmm.nuc.records import recorded_nuc_recall_policy
                        from fiberhmm.inference.fused_stages import resolve_nuc_recall_policy
                        call_policy=recorded_nuc_recall_policy(bam.header) or 'auto'
                        if chemistry.startswith('hia5'):
                            resolved_policy=resolve_nuc_recall_policy(call_policy,mode)
                            if dataset_call_policy not in (None,resolved_policy):
                                raise ValueError(f'{ds.label}: its BAMs were called with different nucleosome recall '
                                    f'policies ({dataset_call_policy} and {resolved_policy}); the Hia5 replay needs one. '
                                    'Load them as separate datasets or re-call them with one --nuc-recall-policy.')
                            dataset_call_policy=resolved_policy
                        topology_replay=topology_replay or call_policy=='topology'
                        cached_file=alignment_cache.get(input_index,{}) if alignment_cache is not None else None
                        cached_keys={id(a):k for k,a in cached_file.items()} if cached_file is not None else None
                        alignments=(a for k,a in cached_file.items() if replay_key(input_index,k) in lookup) if cached_file is not None else bam.fetch(actual,lo,hi)
                        for alignment in alignments:
                            if alignment.is_secondary or alignment.is_supplementary:continue
                            if replay_names is not None and alignment.query_name not in replay_names:continue
                            key=replay_key(input_index,cached_keys[id(alignment)] if cached_keys is not None else hashlib.sha256(alignment.to_string().encode()).hexdigest())
                            if key not in lookup or key in found:continue
                            if request.get('_record_gate') is not None and cached_keys is None:
                                # the scan read policy's quality gates, as the evidence load applied them
                                request['_record_gate'].transform(alignment,path)
                            if len(found)%32==0:
                                report(progress,'native',f'{ds.label}: replaying the native caller {len(found)}/{len(lookup)} alignments',
                                    dataset_id=dsid,completed=len(found),total=len(lookup),unit='alignments')
                            else:progress('native',None)
                            # Identical SAM records may be distinct retained evidence
                            # units. Replay every unit; never collapse them in this lookup.
                            for read,u in lookup[key]:
                                if use_m5c:condition_unit_on_m5c(alignment,u,cpg_policy)
                                if options['input'].correct_native:
                                    if options['cr'].engine in STAGED_LIKE and chemistry.startswith('hia5') and options['families'].recall_hia5_nucleosomes:
                                        from fiberhmm.inference.consensus.upstream_recall import (recall_hia5_alignment,install_recall,
                                            MOLECULE_RECALL_FAILURES)
                                        try:
                                            recalled=recall_hia5_alignment(alignment,u,model,preset['strand_mode'],mode,context_size,preset.get('prob_threshold'),
                                                minimum_llr,minimum_opportunities=options['input'].native_minimum_opportunities,
                                                split_minimum_llr=options['families'].nuc_split_minimum_llr,
                                                maximum_alignment_gap_bp=options['input'].native_maximum_alignment_gap_bp,
                                                minimum_nfr_length=options['input'].minimum_nfr_length,
                                                legacy_annotation_frame=legacy_frame,nuc_recall_policy=call_policy)
                                        except ValueError as error:
                                            # One inconsistent molecule (e.g. a whole-read nucleosome
                                            # annotation) must not abort the dataset: exclude it, with a receipt.
                                            if not str(error).startswith(MOLECULE_RECALL_FAILURES):raise
                                            recall_excluded[id(u)]=dict(unit_id=u['unit_id'],read_name=alignment.query_name,reason=str(error))
                                            continue
                                        install_recall(u,recalled)
                                        continue
                                    replay_unit=u
                                    if options['cr'].engine==HARMONIZATION_MODE:
                                        domains=[[max(start,a),min(end,b)] for a,b in u['msp_intervals'] if a<end and b>start]
                                        replay_unit=dict(u,msp_intervals=domains)
                                        u['provenance']['native_replay_scope']=dict(region=[start,end],effective_msp_intersections=domains,
                                            minimum_nfr_length=options['input'].minimum_nfr_length,boundary_clipping_is_scope_not_quality=True)
                                    calls=replay_alignment(alignment,replay_unit,model,preset['strand_mode'],mode,context_size,preset.get('prob_threshold'),
                                        minimum_llr,minimum_opportunities=options['input'].native_minimum_opportunities,
                                        minimum_nfr_length=options['input'].minimum_nfr_length,use_m5c=use_m5c,cpg_mask_policy=cpg_policy,
                                        maximum_alignment_gap_bp=int(getattr(options['input'],'native_maximum_alignment_gap_bp',0)),
                                        circular=circular_calls)
                                    u['native_multi_interval_calls']=calls;u['native_multi_interval_tf_intervals']=[c['interval'] for c in calls]
                            found.add(key)
                if len(found)!=len(lookup):raise ValueError(f'{ds.label}: could not identify every representative alignment for native replay')
                pad=evidence_pad(options)
                if pad is not None:
                    # Replay decoded whole alignments; keep its calls, recalled nucleosomes and MSPs that overlap the
                    # padded window (whole), as the loader did for the BAM's own calls.
                    from fiberhmm.inference.evidence_crop import crop_unit_intervals
                    for unit in units:
                        crop_unit_intervals(unit,start-pad,end+pad)
                if alignment_cache is not None:
                    # A replayed alignment is never needed again: its replacement fields are in the
                    # replay cache. Drop the whole SAM record (sequence, MM/ML, every tag) now, so a
                    # sampled load holds only alignments still waiting for replay (e.g. DAF
                    # duplicates that may become representatives in a later tranche).
                    for input_index,key in found:
                        for cached_file in ([alignment_cache.get(input_index,{})] if per_file else alignment_cache.values()):
                            cached_file.pop(key,None)
                if replayed is not None:
                    # A recall exclusion is a replay outcome too: cache it, so a later tranche that meets the molecule
                    # again (its alignment already dropped) excludes it as this one did (3.3.1 stopped there).
                    for receipt in recall_excluded.values():
                        if receipt['unit_id'] in before_replay:replayed[receipt['unit_id']]=(None,dict(receipt))
                units,diagnostics=_exclude_recall_failures(units,recall_excluded,ds.label,diagnostics)
                if replayed is not None:
                    for unit in units:
                        uid=unit['unit_id']
                        if uid in before_replay:
                            replayed[uid]=_replay_changes(before_replay[uid],unit)
            if unit_hook is not None and use_m5c:
                units=[unit_hook(unit) for unit in units]
            # Keep chemical CT/GA order, but never split Hia5 by mapping orientation.
            units.sort(key=lambda u:((0 if u['strand']=='CT' else 1),u['unit_id']) if chemistry in ('ddda','dddb') else (0,u['unit_id']))
            model_hash=hashlib.sha256(model.emissionprob_.astype('<f8').tobytes()).hexdigest()
            from fiberhmm.core.bam_reader import daf_run_mask_min_length,daf_run_mask_policy
            strata.append(dict(dataset_id=dsid,stratum_id=dsid,chemistry=chemistry,units=units,
                model_manifest=dict(preset=chemistry,emissions_sha256=model_hash,efficiency_scaling=False,
                    **(dict(daf_snp_mask=snp_receipt) if snp_receipt and chemistry in ('ddda','dddb') else {}),
                    # Recorded only when the mask is on, so unmasked input digests
                    # (and family tokens) match runs made before the option existed.
                    **(dict(daf_run_mask_min_length=daf_run_mask_min_length(),daf_run_mask_policy=daf_run_mask_policy())
                       if chemistry in ('ddda','dddb') and daf_run_mask_min_length() else {}),
                    # DAF evidence order (check_saved_evidence refuses DddB evidence without it).
                    **(dict(daf_evidence_order=DAF_EVIDENCE_ORDER) if chemistry in ('ddda','dddb') else {}),
                    native_minimum_llr=minimum_llr if options['input'].correct_native else None,
                    replay_scope=('query_nuc_recall_then_TF_replay' if any('upstream_nuc_tf_recall' in u for u in units) else
                        'fixed_MSP_intersection_with_analysis_region' if options['cr'].engine==HARMONIZATION_MODE else 'fixed_MSP_only') if options['input'].correct_native else 'existing_calls',
                    legacy_hia5_annotation_frame=options['input'].legacy_hia5_annotation_frame if chemistry.startswith('hia5') else None,
                    native_minimum_msp_bp=options['input'].minimum_nfr_length,
                    native_minimum_opportunities=options['input'].native_minimum_opportunities,
                    upstream_nuc_tf_recall=any('upstream_nuc_tf_recall' in u for u in units),
                    upstream_nuc_tf_settings=next((u['upstream_nuc_tf_recall']['settings'] for u in units if 'upstream_nuc_tf_recall' in u),None),
                    # Only when a BAM's calls used topology, so default manifests (and digests) are unchanged.
                    **(dict(call_nuc_recall_policy='topology')
                       if options['input'].correct_native and topology_replay and any('upstream_nuc_tf_recall' in u for u in units) else {}),
                    # DddA only, so DddB/Hia5 manifests (and their digests) are unchanged.
                    **(dict(cpg_mask_policy=cpg_policy,
                            ddda_ucg_molecules=sum(bool(u['provenance'].get('ddda_ucg_islands')) for u in units))
                       if chemistry=='ddda' else {}),
                    # Only when the BAMs' recorded --no-use-m5c turned the mask off, so default manifests are unchanged.
                    **(dict(cpg_mask_source='recorded --no-use-m5c')
                       if chemistry=='ddda' and cpg_policy=='off' and not ddda_cpg_mask_explicit(options['input']) else {}),
                    m5c_conditioned_opportunities=sum(u['provenance'].get('native_m5c_excluded_opportunities',0) for u in units)),
                evidence_units=dict(**collapse,physical_duplex_independence_established=bool(units) and all(u.get('physical_source_names') for u in units),joint_duplex_units=sum(bool(u.get('physical_source_names')) for u in units)),load=diagnostics))
            # Release this dataset's decoded reads before the next dataset decodes (they are not part of the payload).
            reads=representatives=projections=lookup=None
    return dict(region=dict(chrom=chrom,start=start,end=end),strata=strata)
