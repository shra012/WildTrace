# WildTrace Studio portrait examples

Seven portraits made in WildTrace Studio, as stroke trajectories for the xArm 7 and as clean line diagrams.
The trajectories are in `isaac-sim/inputs/trajectories/Face/` (`studio_example<N>.json` and
`studio_example<N>_simplified.json`) and appear in the Studio UI gallery under **Face** with the `example` badge.

The **Photo** column shows the portrait photo for each example (`photo/studio_example<N>_photo.png`, examples 1-4).
Diagrams (`<name>.svg` and `<name>.png` here) are rendered straight from the trajectories, one polyline per stroke.
Where the example was drawn on the physical arm, the last column links the wrist-camera photo of the real sheet
(run data in `isaac-sim/results/studio_portraits_hardware/`).

**Simplified** versions are what the arm draws: strokes whose ends touch within 1 mm are joined, strokes under 3 mm
are dropped (except around the eyes), points are thinned to 0.15 mm (Douglas-Peucker) and strokes are ordered
nearest-neighbour to cut pen-up travel. Example 7 comes from a centre-line trace of a line-art image; its file is
stored with the true aspect ratio (the Studio export stretched x and y separately), and the man's face is kept as
drawn in the simplified version.

| # | Portrait | Photo | Original | Simplified | Drawn on the arm |
|---|---|---|---|---|---|
| 1 | curly hair | ![](photo/studio_example1_photo.png) | [![](studio_example1.png)](studio_example1.svg)<br>232 strokes, 1498 points | [![](studio_example1_simplified.png)](studio_example1_simplified.svg)<br>138 strokes, 1414 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261119/example1_simplified/closeup.png): simplified, 2026-11-19, 19 min, real-tip RMSE 0.372 mm |
| 2 | short bob | ![](photo/studio_example2_photo.png) | [![](studio_example2.png)](studio_example2.svg)<br>183 strokes, 927 points | [![](studio_example2_simplified.png)](studio_example2_simplified.svg)<br>96 strokes, 859 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261112/example2_part2/park_photo.png): original, 2026-11-12, two parts (stopped at stroke 106), RMSE 0.387 mm (part 2) |
| 3 | long straight hair | ![](photo/studio_example3_photo.png) | [![](studio_example3.png)](studio_example3.svg)<br>199 strokes, 986 points | [![](studio_example3_simplified.png)](studio_example3_simplified.svg)<br>130 strokes, 923 points | not drawn yet |
| 4 | older man, sweater | ![](photo/studio_example4_photo.png) | [![](studio_example4.png)](studio_example4.svg)<br>352 strokes, 1185 points | [![](studio_example4_simplified.png)](studio_example4_simplified.svg)<br>225 strokes, 1081 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261112/example4_simplified_part2/closeup.png): simplified, 2026-11-12, two parts, RMSE 0.39 mm (part 2) |
| 5 | beard | none yet | [![](studio_example5.png)](studio_example5.svg)<br>406 strokes, 1367 points | [![](studio_example5_simplified.png)](studio_example5_simplified.svg)<br>147 strokes, 1200 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261119/example5_simplified/closeup.png): simplified, 2026-11-19, 21 min, RMSE 0.361 mm |
| 6 | glasses, collared shirt | none yet | [![](studio_example6.png)](studio_example6.svg)<br>127 strokes, 556 points | [![](studio_example6_simplified.png)](studio_example6_simplified.svg)<br>55 strokes, 481 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261119/example6_simplified/closeup.png): simplified, 2026-11-19, 8.5 min, RMSE 0.371 mm |
| 7 | couple | none yet | [![](studio_example7.png)](studio_example7.svg)<br>610 strokes, 3323 points | [![](studio_example7_simplified.png)](studio_example7_simplified.svg)<br>427 strokes, 2340 points | [photo](../../isaac-sim/results/studio_portraits_hardware/20261119/example7_simplified/closeup.png): simplified (his face kept as drawn), 2026-11-19, 55 min, RMSE 0.425 mm |

Studio line-art images are not stored in the repo.
