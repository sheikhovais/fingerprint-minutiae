# Fingerprint Minutiae Extraction

Python implementation of the pipeline described in *Analysis of Biometric Factor Recognition Mechanism*
(Sheikh Ovais, Siddharth Arora, Tejbir Singh, IJPREMS 2(9), 2022, [DOI](https://doi.org/10.58257/IJPREMS1175)).

The pipeline demonstrates fuzzy-rule contrast enhancement, local-threshold binarisation, small-component
removal, skeletonisation, crossing-number minutiae extraction, and a simple neighbour-distance matcher.

![Pipeline output](result.png)

## Requirements

- Python 3.10+
- Dependencies listed in requirements.txt

## Run

```bash
python -m pip install -r requirements.txt
python minutiae.py                    # synthetic test pattern
python minutiae.py my_print.png       # your own image
```

The output figure is saved as result.png by default. Use -o output.png to choose another path.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Scope and limitations

- The paper's implementation was in MATLAB; this repository contains a separate Python implementation.
- The neural-network training step described in the paper is not implemented here.
- The built-in demonstration image is synthetic, not a real fingerprint.
- No accuracy, false-match rate, or false-non-match rate on a real fingerprint dataset is claimed.
- The matcher is an educational baseline: it compares neighbouring minutia distances and does not account
  for ridge direction, minutia type, rotation, or robust geometric alignment.
- Do not use this implementation for identity verification or other security-critical decisions.
