benchprobe 0.2.0 adds two modules. No existing estimator or published number changed.

### Read published evaluation records

`benchprobe.records` turns [Every Eval Ever](https://github.com/evaleval/every_eval_ever) records, the
EvalEval Coalition's shared format, into a table of models by scores that the rest of the library can
analyse. It also checks whether item-level results add up to the score they were published as. It reads
files you already have and downloads nothing.

### Plan an evaluation from a pilot

`benchprobe.plan` takes a small pilot and estimates how many items and runs you need to separate two
models, and the smallest difference a given design can detect. Each answer has a 95 % interval.

```python
from benchprobe.plan import components, detectable_difference, plan

pilot = components(scores)                       # columns: model, item, run, score
print(detectable_difference(pilot, items=500))
print(plan(pilot, difference=0.03, runs=(1, 3), max_items=2000))
```

What to know before relying on it:

- It covers one comparison between two models on independent items. Differences between human or model
  judges are left out.
- It needs a pilot in which every model answers every item equally often. Under 30 items it warns you.
- It agrees with published worked examples, the loosest to within 0.1 percentage points. In simulations
  with pilots of 30 or more items and up to ten planned runs, the 95 % intervals held the true value
  92.8 % to 98.0 % of the time (`docs/reproducibility.md`).
- It has not yet been tried on data from a real evaluation.

### Other changes

- The unused `irt` extra is gone. `pip install benchprobe` already includes everything `benchprobe.irt`
  needs.
- The citation file and README now give the DOI for all versions,
  [10.5281/zenodo.22705350](https://doi.org/10.5281/zenodo.22705350).

### Install

```sh
pip install --upgrade benchprobe
```

Python 3.12 or later. MIT licence; the vendored data keeps its CC BY 4.0 terms.
