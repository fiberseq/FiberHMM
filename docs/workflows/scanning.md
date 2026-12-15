# Scanning features genome-wide: `fiberhmm-scan`

`fiberhmm-scan` runs FiberHMM's pooled feature finders over fixed units of
the genome, a set of windows or a BED file, and writes one versioned **scan
directory**. Three modules ship:

| Module | Finds | Engine |
|---|---|---|
| `fp` | footprint classes and each molecule's membership | the lattice recaller, as `fiberhmm-consensus` runs it |
| `nfr` | NFRs, NFR variants and each molecule's state (EXPERIMENTAL, as `fiberhmm-nfr`) | the accessibility engine, as `fiberhmm-nfr` runs it |
| `peaks` | accessibility peaks with Strong/Medium/Weak/Rare tiers | FiberBrowser's peak scan, ported |

Pooled results (classes, NFRs, peaks, callable territory) are written as
bgzip + tabix tables. Per-molecule results (class memberships, NFR states,
per-molecule scalars) are written into the reads themselves, as extra
groups of the `MA` tag in an annotated copy of each input BAM, so they
follow the molecules through [`fiberhmm-lift`](lifting.md) and FiberBrowser's
live lift. FiberBrowser runs the same engine (`fiberhmm.scan.run_units`) for
its own scans, so a browser scan and a command-line scan of the same units
give the same rows.

Inputs must be called by FiberHMM (`fiberhmm-call`, or `fiberhmm-call
--hmm-only`, whose `tf` group holds the HMM's TF-sized footprints rather
than recalled TFs); the scan does not call footprints.

## Quick start

```bash
# every contig of the header on the fixed grid (or --contigs chr3)
fiberhmm-scan --bam out/sample.calls.bam --genome --contigs chr3 --cores 8 -o out/scan

# the genome-grid units whose zones meet a window (FiberBrowser's view scans print this form)
fiberhmm-scan --bam out/sample.calls.bam --genome --zones chr3:128625000-128725000 -o out/scan_view

# a window or a BED file of units
fiberhmm-scan --bam out/sample.calls.bam --region chr3:128650000-128700000 -o out/scan_window
fiberhmm-scan --bam out/sample.calls.bam --bed promoters.bed --modules fp,peaks -o out/scan_promoters
```

`--modules` chooses the modules (default `fp,nfr,peaks`). Repeat `--bam` for
separate datasets; group files into datasets with `--datasets datasets.json`
(`[{"dataset_id": "A", "paths": ["a1.bam", "a2.bam"]}, ...]`). Datasets are
pooled for discovery, as in `fiberhmm-consensus`, and every result carries
values per dataset and channel. `--bam` datasets are labelled `dataset_1`,
`dataset_2`, ... in a fixed order (by file content), not in the order they
are listed, so listing the BAMs in another order gives the same scan.

## Units, zones and seams

- **Genome and long windows.** Units are 50 kb (`--unit-bp`) at a 25 kb
  stride (`--stride-bp`): each unit computes 50 kb and owns its central
  25 kb, so every owned base has 12.5 kb of context on both sides. 50 kb is
  the engines' analysis budget (`compute.maximum_region_bp`) and is never
  raised silently.
- **Zones of the genome grid** (`--zones CHROM:START-END`, repeatable). The
  genome grid's units whose owned zones meet the window, unchanged: same
  ids, spans and zones as in a `--genome` scan, so a genome scan can reuse
  them and they can reuse a genome scan's (see Resuming). A `--region`
  instead plans its own grid from the window's start, clipped to it. At the
  edges of a `--zones` scan the grid goes on unscanned: a peak that may depend
  on what lies beyond the edge (near it, or tied to it through the tiers'
  masks) or a patch that reaches it is flagged `open_end`, and a footprint class or NFR at the edge is kept by its anchor
  (no neighbour to reconcile with).
- **BED units and short windows.** Each interval is a unit and owns all of
  itself. Overlapping or touching intervals are merged; an interval longer
  than `--unit-bp` is planned as a grid restricted to it.
- **Seams.** A feature near a zone boundary is computed by both neighbouring
  units. The scan keeps one version: the features of both units that touch
  the boundary form connected groups by overlap, and each group is taken
  from the unit whose centre is nearest it. Peaks are joined from per-base
  counts instead, so a peak does not depend on where unit boundaries fall.
- **Empty units** (no read in the unit) are recorded and skipped.

## Per-molecule results: annotated BAMs or tables

| Scan | Default output of per-molecule results |
|---|---|
| `--genome`, or a `--region` longer than one unit | annotated BAMs (`annotated/*.scan.bam`) |
| `--bed`, or a `--region` that fits one unit | tables (`<module>/states.tsv.bgz`, `molecules.tsv.bgz`, ...) |

`--annotate` and `--no-annotate` override the default. A scan whose modules
write no per-molecule results (`--modules peaks`) writes no annotated BAM.
Annotated BAMs are written when every input declares molecular coordinates
(`coord=molecular`, written by FiberHMM 2.13.2 or later), or fibertools is the
last footprint caller on every `@PG` chain. Fibertools inputs need no FiberHMM
re-call. PN, collision-suffixed ID and the command executable identify the
caller; linked sorting passes preserve that provenance. Other inputs make the
whole scan write tables. Records whose calls cannot be put
into molecular frame are counted in the manifest
(`status.records_not_carried`). The scan touches no other annotation of a record. An annotated BAM of
a genome scan holds every record of its input; one of a BED or window scan,
or of a `--genome --contigs` scan that leaves out some contig, holds the
records overlapping the units (records of other contigs are not touched). The scan's `MA` groups:

| Group | Interval | Bytes |
|---|---|---|
| `fpcls` | one per (class, molecule): the molecule's class call if it is a member, else the class span | state (1 member, 2 non-member, 3 abstain), class posterior x255, tier (1 core, 2 edge, 3 loose) |
| `nfrvar` | one per (NFR or NFR variant, callable molecule) | state (1 open, 2 closed), P(variant) x255 (255/0 for an NFR) |
| `nfrmol` | one per record, covering the whole record | openness (x0.004), NFR-sized linkers (count), longest linker (bp, two bytes) |

The `AN` name of a state mark is the hit id in `<module>/hits.tsv.bgz`.
Each group is declared in the header (`MA-TYPES:v1` and a
`FIBERHMM-SCAN-MA:v1` comment with its byte meanings and scale factors). See
the [scan format](../reference/scan-format.md).

Bytes are coarse by design. `--no-annotate` writes the exact values to
`<module>/molecules.tsv.bgz` and `<module>/states.tsv.bgz`.

## Peaks

The `peaks` module gives FiberBrowser's accessibility peaks: per base, the
share of reads whose call there is a gap or shorter than 90 bp, smoothed
over 100 bp, then tiered at 50%, 30%, 15% and 8%. Per-position scores equal
FiberBrowser's. Two rules make grid scans independent of where units fall:

- **Rare tier** (`tier_rule`). Every scan uses `local` by default: a base
  takes part in the rare tier only where at least `min_reads` molecules are
  measured, which does not depend on the view. FiberBrowser uses the same
  rule. Its earlier rule, `max(8%, min_reads / reads in the window)`
  (`window`), changes with the view, so it is accepted for BED and
  short-window scans only.
- **Rows** (`row_rule`). Every scan counts every primary and supplementary
  record by default (`records`). FiberBrowser's earlier rule (`view`: a
  supplementary counts only when its primary is out of view) depends on the
  view and is accepted for BED and short-window scans only.
- `auto` (the default before 3.1) picks `window` and `view` for BED and
  short-window scans and `local` and `records` for grid scans; it is kept
  for one release.

Circular contigs (`@SQ TP:circular`) are not scanned for peaks: FiberBrowser
joins records that run past the contig end with their wrapped tails, which
is not ported yet. Tiers Strong to Weak never depend on the rare-tier rule. The row rule
changes the per-base counts where supplementary alignments lie, so it can
change any tier there. `signal_source` is `accessibility` (default) or
`tf_density`.

## Resuming and reruns

A unit's result is kept as soon as it finishes. After an interruption, run
the same command with `--continue`: finished units are reused, the rest are
computed, and the tables, annotated BAMs and manifest are rebuilt. The
result is byte-identical to an uninterrupted run. `--continue` refuses a
command whose inputs, units, read policy or module settings differ; only
`--cores`, `--window-jobs` and `--json-progress` may change.

A unit's result does not depend on the rest of the plan. The Python API's
`run_units(..., continue_run=True, extend=True)` (FiberBrowser's live scans)
runs another plan in the same directory and reuses every unit result whose
inputs, labels, read policy and module settings match, so extending a view
scan computes only its new units.

`--json-progress` prints progress as JSON lines on stderr (FiberBrowser's
job manager reads the same stream).

## Inspecting a scan

```bash
fiberhmm-scan --inspect out/scan       # summary, plus validation of every table, index and annotated BAM
fiberhmm-scan --schema --modules fp    # every parameter with its default, as JSON
```

```python
from fiberhmm.scan import open_scan
scan = open_scan('out/scan')
scan.hits('fp', 'chr3', 128_600_000, 128_700_000)     # list of dicts, one per class
scan.values('peaks', 'chr3', 128_600_000, 128_700_000)
```

## Parameters

`--parameters params.json` takes one group per module:

```json
{
  "fp": {"recaller": {"stringency": 0.9}},
  "nfr": {"nfr": {"bootstrap": 200}},
  "peaks": {"min_reads": 5, "tier_rule": "local"},
  "read_policy": {"callable_min_molecules": 5}
}
```

`fp` takes `fiberhmm-consensus`'s parameter groups and `nfr` takes
`fiberhmm-nfr`'s (`fiberhmm-consensus --schema`, `fiberhmm-nfr --schema`).
The molecule caps (`--max-discovery-molecules`,
`--max-quantification-molecules`, `--sample-seed`) apply to `fp` and `nfr`
as they do to those commands; an fp or nfr unit then gives the same rows as
`fiberhmm-consensus` or `fiberhmm-nfr` run on that window with the same caps.

To make a scan that FiberBrowser reuses at its default settings, pass the
shipped preset by name:

```bash
fiberhmm-scan --bam reads.bam --genome --parameters browser_defaults -o scan_dir
```

`browser_defaults` is FiberBrowser's default read policy. It hides reads with
fewer than 5 footprints, hides reads without footprint calls, and turns on Hide
terminal gaps at a Max gap of 500 bp:

```json
{"read_policy": {"filters": {"max_terminal_gap": 500, "min_footprints": 5, "uncalled": "exclude"}}}
```

Its read policy is the one FiberBrowser's view scans use at default settings,
so a scan made with it carries the scan key FiberBrowser gives a view at its
defaults, and the browser can reuse it. FiberHMM's own defaults leave every
read in. A file named like a
preset takes precedence over it. In Python, use
`fiberhmm.scan.presets.load_preset('browser_defaults')`.

Python callers can supply `run_units(..., evidence=records)` or a callback
returning records. Supply each dataset's `header`/`headers` and yield complete
`pysam.AlignedSegment` records; multi-input sources yield
`(dataset_id, input_index, record)` tuples. A sorted snapshot in
`work/_evidence` feeds the ordinary loaders and dataset calibrations. Include
the full calibration population. Optional dataset `content_ids` preserve the
identity of the same immutable source records; never reuse an ID after a lift
or another record change. With the same input IDs, header, records, read policy
and settings, units, scan ID, module results and tables equal those of a
BAM-backed run; pass the same evidence again to continue or extend a scan.
Manifest file paths and annotated BAM names describe the snapshot files and may
differ. [Scan directory format](../reference/scan-format.md) describes the
identities. `--inspect` includes `units.zones`.

## Read filters

The read policy can carry FiberBrowser's read-track filters, so a scan reads
the records the browser shows (FiberBrowser sends them with every scan):

```json
{"read_policy": {"filters": {
  "min_footprints": 5, "uncalled": "exclude", "min_fp_quality": 0,
  "signal": {"hideBackground": true},
  "quality": [{"layer": "fire", "quality_name": "aq", "min_value": 230}]}}}
```

- `min_footprints` (default 0): keep a record with at least this many
  footprint calls over the whole record: its `MA` nucleosome calls that place
  on the reference, else its `ns`/`nl` calls, else the stretches between its
  accessible calls, else its `MA` footprint annotations (a TF-only record).
  Legacy `ns`/`nl` and `as`/`al` calls are placed in the frame the file's
  header declares (FiberHMM 3.3.2), as the read track places them.
- `uncalled` (`include` or `exclude`, default `include`): `exclude` drops
  records without footprint calls (no non-empty `MA` nuc/msp/tf group, no
  non-empty `ns`/`nl` or `as`/`al` pair).
- `min_fp_quality` (0-255, default 0): only nucleosome calls of at least this
  quality (`MA` nuc `nq`, legacy `nq`) count toward `min_footprints`; a record
  none of whose scored calls reaches it is dropped.
- `signal` (default `{}`): the signal predicates `hideBackground`,
  `excludeUnscored`, `requireDetectable` and `requireStructure`, read from
  each record's `bg`/`me`/`db` tags and the `FIBERHMM-SIGNAL` header.
- `quality` (default `[]`): layer quality gates. Each drops the intervals of
  the matching `MA` groups whose quality is below `min_value` before any
  module reads them (`fire` gates read FIRE scores, as FiberBrowser does).
  The annotated BAMs keep the source calls unchanged.
- `qcfail` (`include` or `exclude`, default `include`; FiberHMM 3.3.2):
  `exclude` drops plain QC-fail records (FLAG 0x200 without FiberHMM's
  chimera mark), which FiberBrowser hides unless QC-fail reads are shown.
  Marked chimeras follow `chimeras`.
- `consensus_duplicates` (`include` or `exclude`, default `include`;
  FiberHMM 3.3.2): `exclude` drops duplicate records (FLAG 0x400) in the
  consensus loaders too (the evidence `fp` and `nfr` read, and
  `load_bam_payload` with a `record_gate`), which admit them by default.
  `peaks`, `nuc` and the callable territory follow `duplicates`, which
  excludes them by default. It cannot be combined with `duplicates: include`.
- `consensus_nonspanning` (`include` or `exclude`, default `include`;
  FiberHMM 3.3.2): `exclude` keeps only records that cover the whole region a
  consensus load reads (a scan unit, or the region given to
  `load_bam_payload`), as FiberBrowser's Spanning reads only does for Find
  classes. It acts in the consensus loaders only.
- `max_terminal_gap` (an integer >= 0 in bp, or `null`; default `null`, off;
  FiberHMM 3.3.2): FiberBrowser's Max gap ("Hide terminal gaps") as a read
  filter. A record whose first or last call lies further than this from its
  alignment end is left out of every module, calibration and the consensus
  loaders. The calls are those the read track uses: footprints at
  `min_fp_quality`, plus `MA` calls of any kind (a TF call near the end counts).
  QC-fail records and duplicates are judged like any other record. A
  supplementary is kept at `min_fp_quality` 0 (FiberBrowser shows it as
  evidence); under a footprint floor it is judged by its own calls. A record
  whose every footprint fails `min_fp_quality` is left out too, a supplementary
  included. `0` means off, as FiberBrowser's Max gap 0 does.

QC-fail and supplementary records are exempt from the first three. Every
module (`fp`, `nfr`, `peaks`, `nuc`) and calibration reads through them. At
their defaults they are left out of the manifest's read policy, so a default
scan keeps the scan ID of FiberHMM 3.3.0; any other value is part of the scan
ID, and `--continue` refuses a scan made with other filters. FiberHMM never
filters by default: with no read policy, or with every key at its default, a
scan and the consensus loaders give exactly what FiberHMM 3.3.1 gave. The
same holds for the admission keys FiberHMM had before these filters
(`min_mapq`, `duplicates`, `secondary`, `supplementary`, `chimeras`): alone,
they keep 3.3.1's scan IDs and outputs. A scan with one of the filters above
off its default gets a new scan ID in 3.3.2, because the rules below change
what some filtered records give.

Under any of these filters, FiberHMM 3.3.2 also:

- reads the record's `MA` as the read track does: an `MA` FiberHMM cannot
  parse gives way to an `Ma` beside it, and a repeated `nuc` or `msp` section
  with another quality spec (which the read track ignores) is left out, with
  its `AQ` bytes and `AN` names. A record whose only calls sit in such
  sections has no usable call and is left out. An `MA` whose call groups are
  all empty leaves `peaks` to the legacy calls, as the read track's rows and
  Min footprints count do;
- writes such a record to the annotated BAM as the modules read it: the
  unparsable `MA` gives way to a usable `Ma`, whose groups move into the
  written `MA` beside the scan's marks, and repeated sections with another
  quality spec are left out (a record normalizing cannot help keeps its
  tags);
- leaves a footprint the `nq` gate removes as a hole: the stretch it covered
  is unmeasured, never an accessible tile. A record whose every tile the gate
  takes away gives no row, no callable coverage and no consensus evidence
  (the read track draws no row for it), and so does a record whose every
  nucleosome call the gate removes (a hard-clipped supplementary, or a record
  whose tiling is empty either way). With truncated `nq` (fewer qualities
  than calls), the gate applies to every call, as the read track's does, and
  `min_fp_quality` counts a call without a quality;
- treats a dataset the filters leave without calibration molecules as no
  data: `nuc` records it under `no_data` in its calibration record and reads
  no molecule of it (its columns in pooled tables are empty), and the other
  datasets and modules go on. The signal filters of a `signal-bam` input
  count too. Without filters, an empty dataset still stops the scan. Python callers of a module's
  `calibrate` choose with `ScanInputs(..., empty_calibration='no_data')`; the
  default, `'error'`, keeps FiberHMM 3.3.1's error.

`--continue` and extending refuse a scan made under filters by an earlier
FiberHMM (its filters read some records differently); write a new scan.
`consensus_duplicates` and `consensus_nonspanning` act where the consensus
loaders' molecules are read: the loaders leave those records out (and replay
each file on its own). On their own they change nothing else: peaks, the
survey and nuc read records as without filters.

In a filtered scan, `fiberhmm-assoc` takes a molecule's haplotype only from
the records the consensus loaders could have read it from: primary mapped
records at the loaders' MAPQ floor (`input.minimum_mapq`) that overlap one
of the scan's units (cover it, under `consensus_nonspanning: exclude`),
duplicates unless `consensus_duplicates` leaves them out, then the
read-track filters. Python
callers can take the read policy's own admission instead (`duplicates`,
`supplementary`, `min_mapq` and the rest, as the read track shows records)
with `haplotypes_from_bams(..., admission='read_policy')` or
`molecule_table(..., haplotype_admission='read_policy')`. Unfiltered scans
read every record of the molecule, as FiberHMM 3.3.1 did.

### What the filters leave as they are

These differences from the read track are intended (FiberBrowser shows them
the same way where it calls FiberHMM):

- **A low-quality nucleosome becomes an open gap.** A quality gate removes a
  call. The read track and `peaks` leave the stretch it covered unmeasured;
  `nfr`, the transferable states and `fiberhmm-assoc` read it as linker. To
  keep such nucleosomes, lower the gate.
- **MSP-only records keep their MSPs.** A record whose footprints are the
  stretches between its MSPs (no `MA` nuc group, no `ns`/`nl`) keeps every
  MSP under an `msp`/`fire` gate: dropping one would turn an accessible
  stretch into a footprint. Readers that take its MSPs directly see them all.
- **Min footprints 0 with a quality floor.** With `min_footprints` 0 and
  `min_fp_quality` above 0, a record none of whose scored footprints reaches
  the floor is dropped, even when it carries TF calls that the read track
  still shows through its TF layer.

- **Records whose only calls are incompatible repeats.** The read track
  shows such a record as one neutral row; under filters the scan leaves it
  out, because no FiberHMM reader can read it as the read track does.

### Filtered evidence outside a scan

`fiberhmm.inference.consensus.bam.load_bam_payload(..., record_gate=gate)`
(a gate from `fiberhmm.scan.reads.record_gate(filters, paths)`) loads
consensus evidence under the same filters and records them in each
stratum's `model_manifest.read_filters`. `fiberhmm-consensus` and
`fiberhmm-transfer` take no read filters, and refuse saved evidence that was
loaded under filters (`--evidence`, `--resume`); reload it from the BAMs.
`fiberhmm.scan.states.state_at(..., read_policy=manifest['read_policy'])`
reads a record as that scan's consensus loaders did: a record their filters
leave out is `.`. Under `consensus_nonspanning: exclude`, `state_at` and
`state_at_hit` test spanning against the queried interval (for
`state_at_hit`, the hit), not against the scan unit the loaders read: a
record that covers the hit but not its whole unit gives a state there,
although the scan's loaders left it out of that unit.

### Known limits

- **`MA` with only MSP or TF calls beside legacy nucleosomes.** For a record
  whose `MA` holds MSP or TF calls but no `nuc` group, next to legacy
  `ns`/`nl` nucleosomes, the read track, the record filters and `peaks`
  count the legacy nucleosomes, while `nfr` and `nuc` read the `MA` and find
  none. FiberHMM 3.3.1 reads such records the same way. Records written by
  one tool chain (FiberHMM or fibertools alone) do not mix sources like this.
- **Legacy-only files without a frame declaration.** FiberHMM takes the
  frame of legacy `ns`/`nl` calls from the header (`coord=molecular`, the
  `@PG` chain). FiberBrowser, for a file whose header does not say, also
  infers it from the reads' m6A. On reverse records of such a file (for
  example fibertools 0.6 output realigned by another aligner) the filters,
  `max_terminal_gap` included, can place the calls differently from the read
  track.

## Signal-BAM inputs

An explicit `signal-bam` input is an already called BAM with producer-supplied
schema 5 whole-alignment signal evidence (`FIBERHMM-SIGNAL:v1:` provenance,
`tag_schema: 5`). This narrow interpretation of hub request 7 accepts the current
signal format. It does not score raw signal or convert legacy signal schemas.

```json
{"hideBackground": true, "excludeUnscored": true,
 "requireDetectable": false, "requireStructure": false}
```

Save the predicates as `predicates.json`, then run:

```bash
fiberhmm-scan --bam called_signal.bam --input-type signal-bam \
  --signal-filters predicates.json --genome --modules fp,nfr,peaks,nuc -o scan/
```

For mixed inputs, each `--datasets` entry supplies `input_type` and optional
`signal_filters`. Unspecified predicates are false; ordinary called BAMs keep
their existing behavior. Complete retained records are snapshotted once under
`work/_signal` before survey, calibration, sampling and module loading. Every
module and the callable territory therefore see the same filtered population.
Snapshots preserve the original records and record the filter policy and source
content identity. Changing the predicates changes evidence identity, so a
continued scan cannot silently reuse results from another population.

The producer codes are `bg=1` background, `0` detectable, `-1` unclassified,
`-2` unscored. Optional `me` JSON supplies status and structure. Unknown or
inconsistent evidence obeys the unknown/unscored gate; requiring structure needs
`supported` and a finite numeric score.

Execution timings are recorded in `run.json` (excluded from reproducible
outputs): calibration seconds per module, summed unit seconds per module, and
finalization wall time. Unit seconds include loaders, per-record outputs and
scratch writes; concurrent units overlap, so their sum is worker time rather
than elapsed scan time. Empty or reused units contribute no new module work.

Large tables use bounded sorted runs and a stable external merge. Nuc stitching
assembles only requested tracks and patch slices from unit archives, avoiding
an eager copy of all contig tracks. Some statistical work arrays still span a
whole contig. Performance measurements and their extrapolation limits are in
[the performance report](../reference/scan-performance.md).
