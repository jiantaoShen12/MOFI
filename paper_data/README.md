# Data used by the manuscript notebooks

Cell counts, feature counts and time indices describe the notebook inputs. The table links to the original datasets.

| Data | Cells and modalities | Time points | Features before PCA | Original source |
| --- | --- | --- | --- | --- |
| Kidney organoid | 55,177 nuclei; RNA and ATAC gene activity. Broad labels: nephron progenitor, developing tubule, mature tubule and podocyte. | Days 7, 12, 16, 19 and 26 (indices 0–4). | RNA 2,041; ATAC 2,068. | [GSE213152](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213152); Yoshimura et al., *A single-cell multiomic analysis of kidney organoid differentiation*, PNAS (2023), [PMID 37155865](https://pubmed.ncbi.nlm.nih.gov/37155865/). |
| Hematopoiesis | 28,087 cells from donor 31800; RNA and protein. Labels: HSC, EryP, NeuP, MasP, MkP and MoP. | Days 2, 4, 7 and 10 (indices 0–3). | RNA 2,000; protein 103. | [GSE305370](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305370); [2022 Open Problems multimodal challenge](https://openproblems.bio/events/2022-08_neurips/). The GEO record links [PMID 41129612](https://pubmed.ncbi.nlm.nih.gov/41129612/). |
| Brain organoid | 9,894 observations; RNA and ATAC gene activity. Labels: EB, nect, nepi and organoid. | Days 4, 7, 9, 11, 12, 18, 21, 26, 31 and 61 (indices 0–9). | RNA 2,000; ATAC 2,000. | [E-MTAB-12001](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12001), [E-MTAB-11998](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11998); *Inferring and perturbing cell fate regulomes in human brain organoids*, Nature (2022), [PMID 36198796](https://pubmed.ncbi.nlm.nih.gov/36198796/). |
| Human cortex | 6,163 nuclei; RNA and ATAC gene activity. Labels: RG, IPC, IN-fetal, IN-CGE and IN-MGE. | Gestational weeks 18, 19, 23 and 24 (source study labels), and infancy (indices 0–4). | RNA 2,000; ATAC 2,000. | [GSE204684](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE204684); *Multi-omic profiling of the developing human cerebral cortex at the single-cell level*, Science Advances (2023), [PMID 37824614](https://pubmed.ncbi.nlm.nih.gov/37824614/). |

The brain-organoid input computationally matches RNA and ATAC profiles from separate experiments. Stage filtering removes 106 Day 16 metacells from the 10,000-row matched input. Data use follows the terms of each source.

The HSPC CITE-seq time course was used in the 2022 Open Problems competition and later described by [DeMeo et al.](https://doi.org/10.1126/science.adi8577), whose data-availability statement identifies GSE305370. The prepared MOFI input uses a filtered subset of donor 31800 at days 2, 4, 7 and 10. GEO also records a Day 3 sample for the same donor ([GSM9170310](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9170310)).

[figure4f_mean_trajectories.csv](figure4f_mean_trajectories.csv) contains mean RNA and protein trajectories from the fine-tuned HSPC fit for 8,356 starting cells, at ten model times and five doses (−8, −4, 0, +4 and +8). The notebook anchors the zero-dose curves to the four observed means and applies the same offset to every dose within each assay.

The kidney organoid inputs store the manuscript cell labels, including `dev`, in `obs["cell_type"]`. The five-class classifier was fitted on the 60,845-cell cohort. The notebook analysis uses the 55,177-cell subset.

The kidney ATAC trajectory panel uses the full 60,845-cell fit. Its inputs include ten 50-PC starting profiles, the evaluation grid, reference time and cell-type labels, and the fitted UMAP.

The input includes the processed feature matrices used for PCA, the first 50 principal components, feature names and the fitted PCA arrays.

The release includes the fitted cell-type classifiers. For brain organoids, the nepi and nect coefficient rows were exchanged to match the supplied labels.

The kidney ATAC UMAP includes the 50-dimensional reference data, search index and fitted 2D embedding used for projection.

### HSPC transformation UMAPs in Fig. 4D–E

[figure4de_masp_programs.csv](figure4de_masp_programs.csv) contains the archived MasP UMAP coordinates, the L2 norm of each 50-component response vector, and the reference class assignments for 2,000 RNA genes and 103 proteins. The archived UMAPs used five neighbors, min_dist 0.05 and seed 42. Notebook 02 refits K-means on these coordinates and ranks each class by its mean response norm. The RNA panel displays the top six of ten classes, and the protein panel displays all six. This replay covers the scatter plots in Fig. 4D (left) and Fig. 4E. Fig. 4D's right-hand enrichment network appears in the manuscript figure only.

### Fig. 5 developmental programs and PRTG

[figure5b_program_scores.csv](figure5b_program_scores.csv) contains the original per-assay program scores used to construct the manuscript Fig. 5B. It contains observations at all ten sampled stages and reconstructions at nineteen model times. The three programs are scored separately in RNA expression and ATAC gene activity, using the gene sets for each assay in [the analysis configuration](../configs/analysis/ho.yaml). Fig. 5B takes the arithmetic mean of the two z-scores for each program, time and source (observed or reconstructed).

The [brain organoid notebook](../notebooks/03_human_organoid_and_figure5.ipynb) computes the means and redraws Fig. 5B from the public scores. It redraws the manuscript Fig. 5C from [figure5c_prtg.csv](figure5c_prtg.csv), which contains the observed and predicted values at the ten stages of the 63-source fit. The optional MOFI_FIGURE5_ARCHIVE environment variable points to a local copy of the archived population means and PCA loadings.

### Cortical Fig. 6 perturbation

Fig. 6C compares the same six starting cells at 0 and +2 SD. Fig. 6D uses all 956 Week 18 cells and integer ERBB4 shifts from −3 to +3 SD. All doses use the same PCA projection, including zero. Terminal particle masses weight the classifier probabilities.
