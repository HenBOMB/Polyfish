# V1 starting boards

These are unplayed saved states from the public generator at
[98a7e8db](https://github.com/HenBOMB/Polyfish/tree/98a7e8db/polyfish-rs).
They keep the same replay commands and strategic situations meaningful
after the seed change. Each line inside `tiles` is one board row.

To regenerate, serialize `generate(MapGenSettings { ... })` at that revision
with Drylands, Legacy, version 115, and the settings below. The strategy
cases use symmetric maps. The replay cases use asymmetric maps.

| Case | Size | Seed | Tribes |
| --- | --- | --- | --- |
| rewind | Small | 0 | Imperius, Bardur |
| harvest | Small | 1 | Imperius, Bardur |
| quadrant | Normal | 9 | Imperius, Bardur |
| partial | Small | 3 | XinXi, Imperius |
| archery | Tiny | 1410088 | Imperius, Bardur |
| smithery | Tiny | 1617137 | Bardur, Oumaji |
| chivalry | Tiny | 1616004 | Hoodrick, Yadakk |
