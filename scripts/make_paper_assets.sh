#!/usr/bin/env bash
# Rebuild every table, figure and plotting CSV of the paper from the per-item result files (CPU only, < 1 minute).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=analysis
python analysis/plotdata.py results/confirmation paper_assets/plot_data          # cells.csv, deltas.csv, judge.csv
python analysis/figures.py paper_assets/plot_data paper_assets/figures            # Figures 1-5 (PDF + PNG)
python analysis/paper_tables.py paper_assets/plot_data paper_assets/tables        # Tables 4 and 5
python analysis/stateonly_table.py results paper_assets/plot_data paper_assets/tables          # Table 6 + stateonly.csv
python analysis/appendix_tables.py results/confirmation paper_assets/plot_data paper_assets/tables  # Appendix D, C tables + twins.csv
python analysis/tables.py paper_assets/plot_data paper_assets/SUMMARY                # markdown summary of all main numbers
echo "assets written to paper_assets/"
