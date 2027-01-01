# Fingerprint Minutiae Extraction

Python implementation of the pipeline described in *Analysis of Biometric Factor Recognition Mechanism*
(Sheikh Ovais, Siddharth Arora, Tejbir Singh, IJPREMS 2(9), 2022, [DOI](https://doi.org/10.58257/IJPREMS1175)).

Steps: fuzzy-rule contrast enhancement, binarisation, thinning, crossing-number minutiae extraction,
and a simple neighbour-distance matcher.

![Pipeline output](result.png)

## Run
    pip install -r requirements.txt
    python minutiae.py                   # synthetic test pattern
    python minutiae.py my_print.png      # your own image
    pip install pytest && pytest

## Scope
- The paper's work was in MATLAB; this is a new Python version written afterwards.
- The paper's neural-network training step is not implemented.
- The demo image is synthetic, and no accuracy on real fingerprint data is claimed.
- The matcher is a teaching baseline and ignores ridge direction and minutia type.
