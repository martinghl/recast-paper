# Analysis notebooks

The notebooks that computed the result tables in `../code/` and the Supplementary Data from the expression counts of the
public datasets. They are stored without outputs.

They need the public datasets and models listed below and, for some steps, a GPU, so they do not run from this
repository alone. To draw the figures from the result tables you need none of this: see `../README.md`.

## Finding the code behind a result

`MAP.tsv` has one row per figure panel and per sheet of the Supplementary Data:

| Column | Contents |
|---|---|
| `item` | Figure panel or Supplementary Data sheet |
| `drawn_by` | The script in `code/` that draws it |
| `data` | The tables in `code/` that it reads |
| `computed_by` | The notebooks that computed those tables |
| `notes` | Anything the files alone do not say |

The first cell of each notebook says what it reads, which notebook wrote it, and what it writes.

## Folders, in the order in which they are run

| Folder | Contents | Results |
|---|---|---|
| `marker_benchmark/` | The subtypes, their marker panels, the gene lists of all methods and their scores | Fig. 3; Supplementary Figs. 3, 4 |
| `signature_properties/` | Targets, encoder and sample size; deletion and insertion; cell replacement; sensitivity; the CD8 T-cell example | Fig. 2; Supplementary Figs. 1, 6 |
| `encoders/` | RECAST with five encoders | Supplementary Fig. 2 |
| `reference_choice/` | One target against different references | Fig. 4 |
| `enrichment/` | Transcriptional programs in the signatures | Fig. 5; Supplementary Fig. 7 |
| `program_scoring/` | Scoring single cells with marker panels | Fig. 6; Supplementary Fig. 8 |
| `whole_atlas/` | Broad cell types: marker recovery, AUROC and selection time | Supplementary Figs. 5, 10 |
| `cell_cycle/` | Cycling against non-cycling cells of the same type | Supplementary Fig. 5 |
| `transfer/` | Signatures used in another dataset | Supplementary Fig. 9 |
| `supplementary_data/` | The Supplementary Data workbook | Supplementary Data 1 to 16 |

Within a folder the numbers give the order. One notebook is run in two parts: sections 1 and 2 of
`marker_benchmark/09_marker_recovery` come before `08_random_control`, the rest after it. The folders after
`marker_benchmark/` read the table of the 107 subtypes that these two sections write.

Other files:

| Path | Contents |
|---|---|
| `cells/` | The cells of every group, with their subtype. A cell is named by the first 16 digits of the md5 of its name in the public deposit |
| `gene_sets/` | The gene-set collections of the enrichment and cell-cycle analyses, and the gene list of the encoder (`go_genes.txt`). Checksums: `SHA256SUMS`, after decompressing |
| `marker_benchmark/panels/` | The rules and the script of the CellMarker panels, and the panels |
| `shared_code/` | Modules and scripts that several notebooks use |
| `released_package/` | RECAST's cell scores of Fig. 6 and Supplementary Fig. 8 with `recast.CellScorer` |
| `data_sources.tsv` | The datasets, their accessions and the analyses that use them |
| `environments/` | The conda environments |

## Input datasets

The expression data are public; `data_sources.tsv` gives the accession of every dataset and the number of cells kept. The
code that downloads the deposits and brings them into one format is not part of this repository. The notebooks read two files
per dataset from `/path/to/work/datasets/<dataset>/prepared/`:

| File | Contents |
|---|---|
| `<dataset>.h5ad` | `X`: the deposited counts, unchanged. `obs`: the cells under their names in the deposit, with `label` (the authors' annotation), `donor`, `library` and the columns of the deposit. `var`: `symbol_deposited` (the gene name in the deposit), `symbol` (the approved HGNC symbol) and `gene_id` |
| `<dataset>_cells.csv` | The table of the cells; the column `cell` holds the name |

Cells were kept if they come from a control sample, have an author label that names a cell type, at least 200 detected genes
and at most 50% mitochondrial counts. For the datasets that only the main set uses, donors in SCimilarity's table of samples
were left out. The cells that entered each comparison are listed in `cells/`, so their counts can be taken from the deposits
directly.

`<dataset>` is the name of the dataset in lower case; the others are `hlca` (Human Lung Cell Atlas), `htan_vumc` (HTAN),
`tabula_sapiens_si` (Tabula Sapiens), `seaad_mtg` (SEA-AD), `psychad_aging` (PsychAD), `pd_atlas` (PD atlas),
`dominguez_conde`, `ss3_pbmc` (Smart-seq3 PBMC) and `citeseq` (CITE-seq CBMC).

## Which code computes RECAST

The signatures come from the released package (`recast` 0.8.2: `recast.cluster_attribution` or `recast.attribute`) in
`marker_benchmark/`, `encoders/`, `reference_choice/`, `whole_atlas/` and `cell_cycle/`; the enrichment and the transfer read
the lists of `marker_benchmark/` and `signature_properties/`. Analyses that change one step of the method, or need the steps
one by one, use `shared_code/encoder_attribution.py`, which writes the same computation out: `signature_properties/` and the
weights of `program_scoring/`. For the scores, `released_package/program_scoring.py` repeats all 28 tasks with
`recast.CellScorer`.

## External files

| Placeholder in the code | What to put there |
|---|---|
| `/path/to/recast-paper` | This repository |
| `/path/to/work` | The working folder. Notebooks create their folders in it |
| `/path/to/gpu_work` | The same folder on a computer with a GPU; it may be `/path/to/work` |
| `/path/to/envs/<name>` | The conda environment of `environments/<name>.yml` |
| `/path/to/scimilarity` | The model folder of SCimilarity v1.1 (Zenodo record 10685499) |
| `/path/to/SIGnature/src` | github.com/Genentech/SIGnature, commit c1546cb |
| `/path/to/RankCorr` | The code of RankCorr, commit a791a36 |
| `/path/to/downloads/human_cell_marker_new.txt` | The human cell markers of CellMarker 3.0 (md5 04ddbf508e2057b4656d22ced340b10d) |
| `/path/to/downloads/hgnc_complete_set.txt` | The HGNC complete set (md5 cfb3e2337755e56baa4fa648a96765b2) |
| `/path/to/downloads/zhao2020/` | From Zhao et al. 2020 (doi:10.1038/s41421-020-0157-z): the supplementary workbook `41421_2020_157_MOESM2_ESM.xlsx` (md5 138a5322b464a43ddb5563e0ce94ae55) and the full text from Europe PMC (PMC7186229) as `fulltext.xml` |
| `/path/to/baron_endocrine_cells` | Counts, gene names and labels of the four endocrine cell types of Baron et al. (GSE84133) |

The other encoders are listed in `encoders/01_encoders_and_inputs`, scMarkerGene's scripts in
`marker_benchmark/04_methods_main_set`.

## Names

| Name | Meaning |
|---|---|
| group, `lineage` | The related subtypes of one lineage in one dataset; subtypes are compared within a group |
| unit | One subtype in one group, written `<group>\|<subtype>` |
| `e_<lineage>_<dataset>` | The 17 groups that only the main set has |
| `fs_*`, `tf_*`, `fs37_*` | The 31 groups of the second set; 16 of them are also in the main set |
| main set | The 107 subtypes of Fig. 3: 33 groups from 22 datasets |
| second set | The 97 subtypes of Supplementary Fig. 4, last rows |
| `recast_M0`, `RECAST_M0` | RECAST |
| `SIGnature_native`, `reference_free` | Reference-free attribution |
| `recall20` | Marker recovery |
