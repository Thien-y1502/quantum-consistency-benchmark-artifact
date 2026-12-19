# fig3: Model ranking reversals and consistency-weight sensitivity



**Research Question:** RQ1 (Model Selection Sensitivity Across 5 Tasks)



**Source Data:** figures_studio/fig3/plot_data.csv (SHA-256: 8ffd3ae8c37cd30c858fa3e8818d122095a3f3b3c16c03c0baf9be6b61a21727)



**Rows:** 29



## Publication Caption

Comparison between trajectory-only and consistency-aware model rankings across frozen benchmarks. Panels (a) and (b) trace rank shifts at weight w = 1.0 for T2b spin-boson (Kendall tau = 0.21, reversing the leading model from Free-linear to CPTP-ME) and T3 gauge-covariant spin rings (Kendall tau = 0.33, preserving GQIN at rank 1 while reordering non-equivariant alternatives). Panel (c) summarizes Kendall tau and 2,000-replicate bootstrap 95% intervals across the prespecified weight grid w in {0.5, 1.0, 2.0} for all five rankable tasks.



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)

