# One million synthetic motorway episodes

A 10,000-episode pilot was followed by one million separately seeded episodes. The larger experiment assigned 250,000 episodes to each of four assumptions about bottleneck persistence and time to bulletin. Each policy saw the same 809,841 bulletins. Episodes without a bulletin stayed in the event and exposure counts. All units are simulated except the explicitly labelled Dutch field diagnostics.

At one warning per bulletin, named-only caught 8,624 section slowdowns, the fixed selector caught 12,837 and upstream-only caught 40,690. The selector improved upon named-only in all four settings and lost to upstream-only in each. Upstream-only generated 10.75 verified false warnings per hit and 40.96% unverified warnings. All four policies exceeded the study's limits of four verified false warnings per hit and 10% unverified. These numbers estimate behaviour under the specific incident and missingness models.

A real-data discrepancy remains. Shorter initiating bottlenecks reduced the average fully observed low-speed spell from approximately 38 minutes to 21 minutes. The archived Dutch capture yielded 10.81 minutes over 32 complete spells. The simulation samples seeded traffic disturbances, while the Dutch capture observes a continuous network. Neither the assumed disturbance duration nor the time between a physical incident and its bulletin is identified by this single capture. Treat the million episodes as a sensitivity analysis. The road-verified field forecasting comparison is still open.

The episode-level CSV can be regenerated with the pinned launcher. It records enough to reconstruct every policy count. Paired intervals in the data tables describe simulation sampling uncertainty within the selected settings. They do not capture uncertainty about transfer to Dutch roads.

## UAEU cluster reproduction

Slurm job `3133894` completed in 35 seconds with exit code `0:0` using four threads. The user-supplied cluster log reports 9.331 seconds of simulation wall time and 37.166 CPU-seconds. Its printed episode totals, four policy summaries and paired selector contrast match the [archived summary](million/summary.json). This reproduces the aggregate outputs for the same seeds and parameters. The underlying per-episode cluster files were not compared.
