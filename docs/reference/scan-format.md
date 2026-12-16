# Scan directory format

The output of [`fiberhmm-scan`](../workflows/scanning.md) (schema
`fiberhmm.scan.v1`). FiberBrowser reads and writes the same format.

## Layout

```
scan_dir/
  manifest.json                 # read this first; no timings
  run.json                      # attempts and timings (not part of the result)
  units.tsv.bgz(.tbi)           # every planned unit
  callable.tsv.bgz(.tbi)        # per dataset: bases with >= callable_min_molecules molecules
  <module>/
    hits.tsv.bgz(.tbi)          # pooled hits after seam reconciliation
    values.tsv.bgz(.tbi)        # per (hit, group) values, long format
    classes|variants.tsv.bgz    # the engine's own table, columns verbatim (fp: classes, nfr: variants)
    states.tsv.bgz(.tbi)        # tables mode only: per (hit, source record) state
    marks.tsv.bgz(.tbi)         # tables mode only: molecule-wide interval marks
    molecules.tsv.bgz(.tbi)     # tables mode only: per source record scalars, exact
    units.tsv.bgz(.tbi)         # tables mode only: engine evidence unit -> member source records
    extra/                      # module records named in the manifest (peaks: calibration.json)
  annotated/                    # annotated mode: one BAM (+ .csi) per input file
  work/                         # per-unit results and resume markers (internal)
```

Two runs with the same inputs, units, read policy and settings write
byte-identical `manifest.json`, tables, indexes and annotated BAMs. Units are
named by the zone they own (`chrom:zone_start-zone_end`).

## Tables

BGZF, one header line starting with `#`, tabix-indexed on columns 1, 4, 5
(`tabix -0 -s1 -b4 -e5`; `.tbi`, or `.csi` for a table with positions at or
beyond 2^29), sorted by contig (header order) and position. Contig names
starting with `#` are refused.
Every table starts with `chrom start end idx_start idx_end`, 0-based
half-open. `idx_start`/`idx_end` are what tabix indexes: equal to
`start`/`end`, except that a zero-width row at `p` indexes `[p, p + 1)` so a
fetch at `p` finds it.

| Table | Columns after the first five |
|---|---|
| `units` | `unit_id zone_start zone_end mode status records` (`status`: done, empty, failed, planned) |
| `callable` | `dataset_id min_molecules` |
| `hits` | `hit_id type anchor strand unit_id score label flags parent_id` + the module's columns |
| `values` | `hit_id group group_kind value_name value lo hi n_molecules n_callable` |
| `states` | `hit_id dataset_id input_index qname record molecule state` + module columns (`state`: 1, 0, .) |
| `marks` | `group dataset_id input_index qname record molecule mol_start mol_len q name` |
| `molecules` | `dataset_id input_index qname record molecule` + the module's scalars |
| module `units` | `evidence_unit dataset_id input_index qname record molecule` |

`input_index` is the record's file within its dataset (its position in the
dataset's `files`), so a record of a multi-file dataset is found without
reading the BAMs, and identical records in two files stay apart.

Module columns:

| Type | Columns |
|---|---|
| `fp.class` | `class_id group start_exact end_exact L0 L1 R0 R1 calls stability status supported_channels` |
| `nfr.region` | `nfr status source callable reads censored overflow_reads profile_peak k closed` |
| `nfr.variant` (parent: its region) | `nfr name L R Lsd Rsd width depth relation prevalence_strict prevalence_em ci_lo ci_hi only with_ref gain_nats stability exp_reads robust` |
| `peaks.peak`, `peaks.broad` | `tier tier_label threshold width summit mean_reads tier_rule row_rule` |
| `nuc.geometry` | `geometry open_end P width molecules patches start_mad end_mad edges fold parent` (states: `reason patch_start patch_end`) |

nuc is a stitch module, but `nuc.geometry` hits come from single BED units
(shared regularity-patch geometries of the unit's molecules, `--nucpatch`):
they are kept by the anchor rule like fp classes, with their values (`share`,
`share_callable` and `share_partial` per dataset and `all`; `share_dm`, the
share of callable molecules standardised to the pooled m6A/kb quintiles, per
dataset when the unit has several, else (and for `all`) the plain callable
share) and per-record
states (`1` carries, `0` absent or partial (reason `partial`: carries only a
geometry folded into this one, see `--nucgeo-fold`), `.` no call or not
spanned).

## Identities

| Identity | Form |
|---|---|
| hit | `hit_id` = `<module>:<type>:<chrom>:<anchor>:<8 hex>` |
| source record | `record` = `<SHA-256 of the record's SAM text>:<occurrence>`, with `qname`, `dataset_id` and `input_index` |
| physical molecule | `molecule` = `mol:v1 <16 hex>`: the digest of the molecule key (`pacbio/<movie>/<zmw>` for PacBio names, else `read/<name>`); records of one engine evidence unit (DAF duplicates, duplex sources) share the smallest key |
| dataset file | `content_id` = `cid:v1:` + SHA-256 of the file size, its first MiB and its last MiB |

`record` always names the record in the **input** BAM. An annotated record
has different bytes; the manifest lists every annotated BAM with its own
`content_id`.

## Manifest

`manifest.json` holds the schema, `scan_id`, the FiberHMM version, the
reference contigs and their digest, the frame (`linear` or `lifted`), the
datasets (canonical `ordinal`, chemistry, files with `content_id`), the read
policy (filters, molecule caps, `callable_min_molecules`), the plan (`mode`,
`unit_bp`, `stride_bp`, `grid_offset`, contigs or zones or regions or BED
digest, merged intervals), each module's version, resolved settings and
`settings_hash`, feature types, columns and MA groups (and, for modules with
scan-wide statistics, `scan_statistics`: nuc's Benjamini-Hochberg threshold
per kind), the outputs (tables with row counts and SHA-256, annotated BAMs)
and the status (units done, empty and failed; seam components; open ends).
A scan with any read filter off its default also records `read_rules` (the
filter rules' revision, `3.3.2`), which enters its `scan_id`; unfiltered
manifests carry none. A `nuc` calibration record lists under `no_data` the
datasets the filters left nothing to calibrate on.

`units.max_terminal_gap_seen` (FiberHMM 3.3.2) records, per unit, the
largest terminal gap among the records the unit's results depend on. Those
are the records the read policy keeps, plus duplicates (the consensus loaders
read them), over the unit and its two planned neighbours, whose results the
seams and the peaks stitch use. A record's terminal gap is the distance from
its first call to its alignment start, or from its last call to its alignment
end, whichever is larger, as the `max_terminal_gap` filter measures it. It is
measured at the policy's effective Min footprint quality,
`units.max_terminal_gap_seen_min_fp_quality`. A module whose calibration reads
records over its own regions (nuc, data-wide by default) gets the same measure
over those records in `units.max_terminal_gap_seen_calibration`:

```json
"units": {"max_terminal_gap_seen": {"chr1:0-50000": 812, "chr1:50000-100000": null},
          "max_terminal_gap_seen_min_fp_quality": 0,
          "max_terminal_gap_seen_calibration": {"nuc": 1530}, ...}
```

At that `min_fp_quality`, a `max_terminal_gap` of at least a unit's value
leaves out none of those records and reads them as this scan did. For a module
with a calibration value, the same holds when the `max_terminal_gap` is also at
least that value. An empty unit is `0`. A value is `null` (not reusable) when
any of these holds:

- a record would be left out at every `max_terminal_gap`, because the quality
  floor fails every footprint;
- a read filter would read a record differently from this unfiltered scan:
  `normalize` would change it, or its `MA` holds no call group beside legacy
  calls;
- two files of one dataset hold the same record (a filtered scan replays each
  file's copy on its own);
- a module reads records past the span the unit and its planned neighbours
  surveyed: nuc reads through the zone's end plus the larger of
  `phase_window_bp` and `enrich_window_bp`, so a BED or region unit without
  that much planned territory to its right is `null`;
- the unit was not measured: its survey was supplied by the caller or written
  by an older FiberHMM.

None of these keys enters the `scan_id`. Manifests from earlier versions lack
them.

Datasets are ordered by their files' content ids (`ordinal`), and engines
see them in that order. A dataset given without a label (`--bam`, or the
Python API without `dataset_id`) is labelled `dataset_<ordinal + 1>`, so
neither labels, nor unit keys, nor rows depend on the order of `--bam`.
`--datasets` keeps the labels it gives.

**Reuse.** A unit's result is keyed by the inputs, labels and read policy,
the module (version, settings, calibration digest) and the unit itself (id,
span, zone), not by the plan. A scan extended with more units
(`run_units(..., continue_run=True, extend=True)`), or a `--zones` subset of
the genome grid, reuses every unit it shares with an earlier scan in the
same directory. Footprint classes and NFRs of units whose two grid
neighbours are planned are the same in both; at an edge they fall back to
the anchor-in-zone rule. Peaks and patches that may depend on what lies
beyond an edge (peaks: within `smooth_width + min_width` of it, or tied to it
through the smoothing and the tiers' masks) are flagged `open_end`; every
unflagged one is the genome scan's. nuc's patches are a Benjamini-Hochberg selection over the
windows a scan tests, so a smaller scan can select other patches from the
same window statistics; its molecule-wide rows (marks, molecules, annotated
groups) do not depend on the plan.

## MA groups

Scan groups are extra groups of the `MA`/`AQ`/`AN` tags, in molecular
coordinates. Each written group is declared twice in the header: in
`MA-TYPES:v1` and in one `@CO FIBERHMM-SCAN-MA:v1:<json>` line:

```json
{"group": "nfrmol", "group_version": 1, "kind": "scalar", "module": "nfr", "module_version": "1.0",
 "scan_id": "…", "settings_hash": "…", "coordinates": "molecular",
 "quality_names": ["openness", "n_nfr", "longest_linker_hi", "longest_linker_lo"],
 "codecs": [{"name": "openness", "nbytes": 1, "scale": 0.004, "offset": 0.0, "unit": "fraction"}, …],
 "state_codes": {}, "an": "group", "calls_program": "fiberhmm-call"}
```

- **Names.** A group's name starts with its module's name (`fpcls`,
  `nfrvar`, `nfrmol`; the nucleosome module's `nucsz`, `nucseg`, `nucmol`,
  `nucreg`, `nucpatch`, `nucgeo`).
  The name never changes; a change of byte layout or meaning bumps
  `group_version`.
- **State groups** (`fpcls`, `nfrvar`, `nucgeo`): one interval per (hit, molecule);
  byte 0 is the state (`1` = state 1, `2` = state 0, `3` = abstain); `AN` is
  the hit id.
- **Scalar groups** (`nfrmol`): one interval covering the record's
  molecule. Each scalar has 1 or 2 bytes: `value = offset + scale * q`,
  `q` = the byte (0-254; 255 = missing) or `256 * hi + lo` (0-65534; 65535 =
  missing).
- **Staleness.** Scan groups describe the calls they were computed from. A
  reader treats them as stale when a footprint-writing `@PG` (other than
  `fiberhmm-lift`) follows the one named in `calls_program`.
- Re-annotating a BAM replaces the groups it writes and keeps every other
  group.

## Python API

```python
from fiberhmm.scan import plan, run_units, open_scan
units = plan(reference, genome=True, contigs=['chr3'])      # reference: contig -> length
run_units([{'dataset_id': 'A', 'paths': ['a.bam']}], units, modules=['fp', 'peaks'], out='scan_dir')
scan = open_scan('scan_dir')
scan.hits('fp', 'chr3', 0, 1_000_000)
```

A module implements `fiberhmm.scan.modules.ScanModuleBase`: `resolve`
(settings), `feature_types`, `ma_groups`, `needs`, `calibrate` (once per
scan; `calibration_uses_plan` says whether the record depends on the plan),
`run_unit` (one unit), `molecule_outputs` (one complete source record,
called once per record genome-wide) and, for modules whose hits are joined
across units, `stitch`. A stitch module with statistics over the whole scan
declares `scan_statistics_tracks`; the scan then runs `stitch_statistics` on
every contig first, `combine_statistics` once, and passes the result to
`stitch` as `scan_statistics=`.

`fiberhmm.scan.state_at(read, 'nfr.region', chrom, start, end)` gives the
state of a transferable feature type on one record without a scan (`1`
open, `0` closed, `.` not callable), by the rule and with the nucleosomes
the scan uses (`fiberhmm.scan.states`).

## Additions in contracts v1.12

Association readers accept manifest-listed annotated BAMs as well as tables.
State groups join by their AN hit IDs; marks project through CIGAR blocks;
scalars decode through declared codecs and retain that codec precision.
Haplotype lookup can use the annotated BAMs. Random transferable M2 backgrounds
still need source evidence to evaluate new positions. The CLI also accepts an
indexed FASTA for M2 matching density and M4 density strata.

Explicit `input_type: "signal-bam"` dataset specifications filter schema 5
producer signal evidence before all scan loaders. Their sorted persistent
snapshots are under `work/_signal`; manifest file entries include
`signal_input` with the predicate policy and original source content ID.
Snapshot content IDs identify the filtered evidence. Existing table columns,
MA groups and default scan behavior are unchanged.
