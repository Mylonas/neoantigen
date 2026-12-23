# Neoantigen Prediction Pipeline

A bioinformatics pipeline for neoantigen prediction from tumour samples, developed as an MSc Bioinformatics thesis at Cardiff University.

**Live thesis:** [https://mylonas.github.io/neoantigen](https://mylonas.github.io/neoantigen)

## Overview

The project presents evidence for the importance of neoantigens in tumour samples and reviews pipelines for their prediction. Neoantigens are tumour-specific mutant peptides that can be recognised by the immune system, making them key targets for personalised cancer immunotherapy.

## Contents

| File | Description |
|------|-------------|
| `thesis.pdf` | MSc thesis: neoantigen prediction pipeline review and analysis |
| `00_workflow.sh` | SLURM job generator for samples SRR057629 to SRR057658 (partial, see below) |
| `rna_seq.py` | Regression and k-nearest-neighbours analysis of a results table (`SRR057629.txt`) |
| `index.html` | GitHub Pages PDF viewer |

## Status

This repository is a partial record of the thesis work, not a runnable end-to-end pipeline:

- In `00_workflow.sh`, the FastQC, TopHat, Opossum, Platypus, snpEff, GATK and bedtools commands are commented out. The NetChop step is the only analysis command left active, and it needs input from the disabled steps.
- ArcasHLA and NeoPredPipe are not invoked by any script here.
- The script relies on the modules and accounts of a specific HPC cluster.
- Input data, reference files and intermediate results are not included.

## Dependencies

| Tool | Purpose | Source |
|------|---------|--------|
| Opossum | Variant filtering | [BSGOxford/Opossum](https://github.com/BSGOxford/Opossum) |
| Platypus | Variant calling | [andyrimmer/Platypus](https://github.com/andyrimmer/Platypus) |
| ArcasHLA | HLA typing from RNA-seq | [RabadanLab/arcasHLA](https://github.com/RabadanLab/arcasHLA) |
| NeoPredPipe | Neoantigen prediction | [MathOnco/NeoPredPipe](https://github.com/MathOnco/NeoPredPipe) |

## System Requirements

- Python 3.7+
- Java-enabled platform (Windows, Linux, macOS)
- 1–16 GB RAM

## Background

Submitted as an MSc Bioinformatics thesis at Cardiff University. The thesis covers variant calling, HLA typing and neoantigen prediction tools for ranking candidate neoantigens from tumour RNA-seq data.
