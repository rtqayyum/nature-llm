# External motorway warning test exposure

| Stage | Access and decision |
| --- | --- |
| Development census | Madrid in August 2024 and Greater Manchester and the West Midlands in September 2025 are exposed for development. The ground-truth sensors were sampled from public inventories. [Development exposure record](../motorway_month/EXPOSURE.md) |
| External specification | Commit cee4bc4f059fab1e6070bdbd69020d04a0c02e59 named Slough, February 2026, the 15–45 minute horizon, warning allowance, investments, controls and go/no-go criteria before accessing speeds in the external sample. |
| Development choice | Leaving each development region out in turn produced 753 observable section onsets. The larger boosted model caught 25 at the development operating point. The reference caught 10. The recommendation and six thresholds were selected using only these development cases. |
| External acquisition | The map identified 69 sites on 15 directional sections, none shared with development. The nearest sampled English development site was approximately 117 km away. Raw site reports for January 25–February 28 were fetched to prepare the two complementary deployments. File download and normalization do not compute external target labels. |
| Calendar-time diagnostic | Specified a secondary replay that issues warnings during all hours, before scoring the external data. It reports verified and unverifiable warnings and does not change the primary choice or threshold. |
| Forecast freeze | Development commit 1ba7181c79b43c14a8e58340e6369ee072aaa256 fixed the selected larger model and all six thresholds. Commit 4909b891c2ec5de7d084a6e8b257e30d9ede1136 froze six arrays of 40,320 external scores each, the issue grid, placements and data hashes before external accuracy was computed. |
| External outcomes | Following the forecast freeze, 156 eligible onsets on 14 sections were scored. The selected model caught three with 38 false alerts. The reference caught seven with 60. An independent replay verified all 156 onsets and the six policies. February 2026 and its preceding reference week for these sites are now exposed. The decision is to defer the investment-advantage claim. |
