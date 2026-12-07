# Entity names in the text (shortcut check)

**Question.** How much does each method rely on the entity names given with each sentence?

**What changes.** text given to the encoder: with entity names (as in data/), without the tags, entities masked

**What stays fixed.** same frozen encoder, same rows and episodes, 8 features

**How to read it.** If every method drops by about the same amount, the cue is shared. If nearest centroid drops much more, part of its accuracy came from matching entity names.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (72 runs) holding result.json, train.log and model.pt.
