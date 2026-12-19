# fig6: Axis-by-axis physical failure breakdown across frozen tasks



**Research Question:** RQ1 / RQ2 (Multi-Axis Blind Spot Diagnostics)



**Source Data:** figures_studio/fig6/plot_data.csv (SHA-256: 9f472577bbca4ed5efd0c7f73f0aa91da8bcd934c42ed2a5eb56f92697a667a3)



**Rows:** 18



## Publication Caption

Axis-by-axis physical failure breakdown explaining why multi-axis auditing captures structural blind spots beyond top-1 rank changes. Panel (a) shows T2a models where Banchi-RNN maintains zero invalid output states yet violates mixture linearity (delta_max = 0.268) and suffers +0.016 unseen-state excess error. Panel (b) shows T2b where Free-linear attains the lowest in-distribution trace distance (0.0028) and negligible linearity defect (3.2e-7) yet exhibits Choi negativity 0.202 and elevated OOD coupling error. Panel (c) shows T3 where QIN-noneq ties GQIN on canonical frames (0.055) with zero invalid outputs yet degrades 3.3x under random local frames (e_max = 0.574).



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)

