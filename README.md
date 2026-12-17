# Certify-then-Recover

![A virtual stain reverses the sign of mixing. Identification bounds show the ambiguity, and whole-field verification estimates cohort mixing.](figures/assets/NM_GraphicalAbstract_certify_then_recover.png)

Software and derived results for **Certifying and recovering spatial cell mixing from virtual immunostains through probability-based tissue verification**.

A stain can count both cell types correctly and still reverse the direction of spatial mixing. On a fixed graph, $D$ is the fraction of edges joining unlike cells minus its expectation under random relabelling at the same cell counts. Positive values indicate mixing and negative values indicate segregation.

### Stage 1 · Certify

The solver bounds $D$ over all label maps compatible with specified false-positive and false-negative counts or budgets. It returns feasible witnesses and outer bounds. A closed optimization gap establishes an exact endpoint. A bound that excludes zero certifies the sign. The flip radius $r_*(0)$ is the fewest label changes that erase or reverse it. Patient-level split conformal calibration supplies error budgets without test labels. Active verification fixes selected cell labels and recomputes the bounds.

### Stage 2 · Recover

When the sign remains uncertain, sample regions of interest (ROIs) with known probabilities and verify every cell in each selected ROI ($r=1$). Graph-PPI learns its control coefficient only from earlier verified units. Tight graph support and the exact observed-residual penalty $R(s)$ yield the `E_eb_opt` e-value interval. An empty interval counts as a miss and gives no direction.

For $D$, split the error budget so that $\alpha_1+\alpha_2=0.05$. Route A certifies the cohort mean or falls back to whole-cohort verification. Routes B and C retain individual certificates and sample the remaining units. C reallocates the unused budget. Marginal certificates alone give no simultaneous cohort guarantee. See the [design and equations](docs/design.md).

## Quickstart

From the repository root with Python 3.10 or later, run the five-second synthetic example.

```bash
pip install -e .
python examples/quickstart_synthetic_tissue.py
```

Four of eight cells are T cells in both maps. A cluster of four errors changes $D$ from +0.2286 to −0.1714. The exact interval is [−0.3714, +0.4286] and the flip radius is two cells. The example then samples a fixed population of 400 synthetic ROIs. It reserves 0.01 for Stage 1 and uses 0.04 for Stage 2. The synthetic error counts are known by construction.

Run the standalone checks without downloading any tissue data.

```bash
pip install -e '.[test]'
pytest tests/test_standalone.py
```

## Code and derived results

The [Python package](src/certify_then_recover/) implements M1–M10. [Results](results/) contains 40 derived tables. Each row below lists the filename stems after the module prefix. A dagger marks a compressed CSV (`.csv.gz`). Other tables end in `.csv`.

| Module | Python source | Tables | Contents |
|---|---|---|---|
| M1 | `identification.py` | `m1_` radius†, phase_transition, solver_checks | Sign radii and solver checks |
| M2 | `audit.py` | `m2_` field_bounds†, audit_summary, patient_scaling | Field bounds and patient aggregation |
| M3 | `certify.py` | `m3_` conformal_patients†, conformal_summary, accuracy_tiers, paired_delta | Patient calibration and simulated errors |
| M4 | `corollary.py` | `m4_` stability_corollary, ensemble_certification, mechanistic_morphotype, spatial_error_corr | Shift stability and error structure |
| M5 | `multigraph_msight.py` | `m5_` multigraph_fields†, multigraph_nonoracle, msight_ftb_bounds†, msight_summary, msight_bruteforce | Three graphs, Geary's $C$ and T-to-B contact |
| M6 | `active_audit.py` | `m6_` active_audit, active_audit_patients†, bruteforce_checks, niche_fields†, niche_audit_cores†, niche_epit_vs_t | Targeted cell verification and lung cores |
| M7 | `recover_gppi.py` | `m7_` design_checks, exact_efficiency, patient_recovery†, recovery_coverage, directional_recovery | Sampling costs, precision and detection |
| M8 | `downstream_contrasts.py` | `m8_` biological_contrasts, contrast_recovery, multimodel_regions, verification_checks | Anatomical contrasts and regional enrichment |
| M9 | `evalue_sharpening.py` | `m9_` exact_checks, width_power_comparison, single_unit_comparison† | Paired interval widths, coverage and power |
| M10 | `joint_pipeline.py` | `m10_` exact_checks, joint_summary, budget_savings | Routing, joint error and cost |

`stats_utils.py` defines paths, patient weights and statistical utilities. With exact error counts for virtual CD3, 674 of 686 fields from 112 patients admitted both signs. Passive calibration certified 0 of 112 patients under the half-count rule, pooled total-error budget and joint L1 tier. Compared with the original M7 e-value intervals, mean width fell by a median of 65.18% across 117 matched cohort settings. Individual intervals remained conservative.

## Reproduce the cohort analyses and figures

The full suite and tissue panels require prepared inputs. Set `CTR_BENCHMARK_ROOT` to their common parent (default `data/`). The public releases below supply the source material. This repository starts from registered cell maps and model readouts. It does not run registration or neural-network inference on raw images.

```text
$CTR_BENCHMARK_ROOT/
├── round12_celltyping_20261202/results/immunocto_patients.csv
├── round37_marker_localization_20261213/
│   ├── data/triad_example.npz
│   └── results/{regions,regions128,virtual_regions,hipi_regions,triplet_measures,triplet_classes}.csv.gz
└── round38_spatial_errors_20261215/
    ├── data/example_{Orion,Schurch,Haist}.npz
    ├── data/niche/{cores.csv,cells.csv.gz,masks.npz}
    ├── results/{Orion,Schurch,Haist}_{cells,adjacency}.csv.gz
    ├── results/{phase,cycle}_readings.csv.gz
    ├── results/{phase,cycle}_trajectory.csv
    └── results/{vm_dense.csv.gz,legacy_exchange.csv}
```

Braces denote separate files. Preserve field identifiers, cell order, physical coordinates and patient or core membership. The Orion roster links regional and cell-level analyses that share patients. Lung analyses use 20 cores as units because independent patient identities could not be established.

```bash
pip install -e '.[full,test]'
export CTR_BENCHMARK_ROOT="$PWD/data"
pytest -q tests/test_full_cohort_suite.py
python -m certify_then_recover.recover_gppi --verify-only
```

The suite contains 43 tests. Tests that need absent cohort files skip individually. M7 verification runs a 500-draw check in memory and exits with a nonzero status on any failed gate. Production modules can replace tables. To preserve the distributed results, copy `results/` to a separate directory and set `CTR_RESULTS_DIR` to that copy before regenerating a module. Both inputs and outputs use that directory.

With the prepared inputs and derived tables in place, run these scripts from the repository root. They write PDF and PNG files to `nature_figures/` under `CTR_RESULTS_DIR` (default `results/`).

```bash
python figures/plot_nm_fig1_2.py
python figures/plot_nm_fig3_4.py
python figures/plot_nm_fig5_6.py
python figures/plot_nm_extended_data.py
python figures/plot_nm_graphical_abstract.py
```

## Public data and models

| Source | Release used |
|---|---|
| Orion CRC | [Paired tiles](https://huggingface.co/datasets/csmp-hub/orion-crc/tree/714eeebfaa79a4b275eadab87d493fc259bb762d), [Lin et al.](https://doi.org/10.1038/s43018-023-00576-1), [access instructions](https://github.com/labsyspharm/orion-crc/blob/main/datarelease-README.md) for `s3://lin-2023-orion-crc/data` |
| Schürch CRC | [H&E](https://huggingface.co/datasets/csmp-hub/schurch-crc/tree/cebdaa5c4aab691d25bed98868b7a3b07659d7de), [Mendeley Data v1](https://doi.org/10.17632/mpjzbtfgfr.1) (`CRC_clusters_neighborhoods_markers.csv`), [SPORA CODEX](https://spora.epfl.ch/docs/) |
| Haist HNSCC | [H&E](https://huggingface.co/datasets/csmp-hub/haist-hnscc/tree/85927b6d25309cda301fe69c70568bbdfa5f7808), [discovery cohort](https://doi.org/10.1016/j.ccell.2026.01.003) (`HNSCCdiscovery_CODEX.csv`), [SPORA CODEX](https://spora.epfl.ch/docs/) |
| Lung cell niches | [cell-niches-data](https://doi.org/10.5281/zenodo.11395885), [Schallenberg et al.](https://doi.org/10.1038/s41467-025-65783-z) |
| VirTues-M2 | [Implementation](https://github.com/bunnelab/virtues-m2/tree/162168896433ca2d7217749bf5ae51bf8989a93c), [virtual staining weights](https://huggingface.co/bunnelab/virtues-m2/tree/baca63c7b458875a1d742e2bfc9a435a1eeb7ba2) |
| HistoPlexer | [Melanoma weights](https://doi.org/10.5281/zenodo.15110117) |
| HIPI | [Implementation and configuration](https://github.com/RonZeira/HIPI/tree/1012aa37e3273115f8fdddbd534717404dbe6d37) |

## Citation and license

Version 1.0.0 of [Certify-then-Recover](https://github.com/Carl6231/certify-then-recover) includes [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json) for release archiving and DOI minting through Zenodo. The software uses the [MIT license](LICENSE). Source images, cell annotations and model weights remain subject to their original terms.

## Authors and contact

Zhenhan Li, Zhi Zeng, Jinyu Chen, Cheng Tang, Boyuan Ma, Wentao Ruan, Liangcheng Chen, Yuxiang Chen, Jian Hao and Xianhu Zhou.

The Second Affiliated Hospital of Guangzhou Medical University, Guangzhou 510260, China

Zhenhan Li and Zhi Zeng contributed equally. Correspondence to [Jian Hao](mailto:haojian@gzhmu.edu.cn) or [Xianhu Zhou](mailto:zhouxianhu@gzhmu.edu.cn). Software contact [Zhenhan Li](mailto:lizhenhan20@gmail.com).

The Guangdong Basic and Applied Basic Research Foundation supported this work (grant 2026A1515012941).
