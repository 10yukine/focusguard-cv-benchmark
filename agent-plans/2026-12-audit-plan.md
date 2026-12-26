# FocusGuard benchmark audit plan, December 2026

Audited at `22df2f9` on `main` (2026-12-16). **Approved so far: this plan on its own branch. Nothing else.** PRs, merges and installs need Joshua's yes.

The timing itself is sound: it waits for the GPU before stopping the clock. What's missing is enough detail for a reader to trust the table.

| # | Item | Win | Risk | Status |
|---|---|---|---|---|
| 1 | Report median and p95, not one mean | One stall can't skew the result | Low | Not started |
| 2 | State each model's input size | Nobody reads it as a same-size comparison | Low | Not started |
| 3 | Record versions, weights and hardware | Results can be repeated | Low | Not started |
| 4 | Test the parts that need no model | Catches mistakes without a GPU | Low | Not started |

## 1. Better timing

In `--benchmark`, around `focusguard.py:172-180`: warm each model with about 10 frames, then make 3 passes over the same captured frames. Keep every frame's time and print median, p95 and frames per second. Change the model order between passes, so heat doesn't always hurt the same one.

## 2. Input sizes

YOLO resizes to 640 px by default, SSD300 to 300, and Faster R-CNN uses its own larger size. Add a column with the size each model really used, read from the model and not typed in. Say in the README that the times are end to end.

This table measures speed only. If the README says one model detects better, that needs labelled images and an accuracy score first.

## 3. Repeatable results

Print the package versions, weight names with SHA-256, device name and frame count under the table. Keep `requirements.txt` loose, and save the exact versions used in a separate lock file beside any published result.

## 4. Tests

Use a fake model to check the confidence filter, the drawing and the median and p95 maths. Skip CI for now, because installing torch on every run costs more than it catches.

**Validate:** run the benchmark twice on the same PC. The medians should agree within about 5%. If they don't, find out why before publishing. **Rollback:** revert.

## Not checked

Nothing was run, because torch and OpenCV weren't installed. Issues and PRs weren't visible.

## Handoff log

- 2026-12-26: Audited, plan written, nothing changed. Next: items 1 to 3 in one PR, run on Joshua's PC.
