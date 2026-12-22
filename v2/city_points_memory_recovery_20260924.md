# City capture-point memory recovery, 24 September 2026

The Zürich pass contains 764,884 frames, 417,934 independent capture
observations and 100,890 points in its largest connected component. The old
four-worker run was OOM-killed after the observed ladder began; only Biel's
complete receipt exists. Its cgroup reached 63.3 GB, with concurrent national
geometry and other jobs. The exact allocation responsible is unproven.

Keep the registered 10 m point unit, every rung through half the point count,
10 null draws and the existing region diagnostics. Build the wide point table
in one concat rather than repeated column insertion; this removes 178
fragmenting insertions in Zürich without changing point labels. Run Zürich
alone with one observed worker and one null worker after geometry, F3 fits
and their immediate consumers have all terminated, under a 70 GiB gate.
Inspect memory peak and the completed output before scheduling the other
cities. Biel remains an earlier completed member of the same generation.
Reducing parallel workers changes throughput, not the regional method.
