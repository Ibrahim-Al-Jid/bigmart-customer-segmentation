# Changelog

**English** | [العربية](CHANGELOG.ar.md)

All notable changes to this repository, newest first.

## 2026-11-27 overhaul

A full review of the project. Each item below was checked against the code and data in this repository.

### What was wrong

- The notebook was not a clean, reproducible pipeline.
- Segments had no business meaning attached to them.

### What was fixed

- Repository renamed to bigmart-customer-segmentation.
- Notebook rebuilt and executed end to end.
- Cleaning pipeline drops no rows.

### What was removed

- The old notebook.

### What was added

- K-Means with k = 5, silhouette 0.280, compared with DBSCAN.
- Five named business segments with a profile table and charts.
- src/ scripts, requirements.txt, docs/methodology.md, saved results.
- English and Arabic README with a language switch.

## Original version

Initial version (2026-02-22): a README and a notebook uploaded under an earlier repository name.
