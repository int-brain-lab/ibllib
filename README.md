# IBL Python Libraries
[![Coverage Status](https://coveralls.io/repos/github/int-brain-lab/ibllib/badge.svg?branch=master)](https://coveralls.io/github/int-brain-lab/ibllib?branch=master)
[![Unit Tests](https://github.com/int-brain-lab/ibllib/actions/workflows/unit-tests.yml/badge.svg?branch=master)](https://github.com/int-brain-lab/ibllib/actions/workflows/unit-tests.yml)
[![Integration Tests](https://github.com/int-brain-lab/ibllib/actions/workflows/integration-tests.yml/badge.svg)](https://github.com/int-brain-lab/ibllib/actions/workflows/integration-tests.yml)

## Description
Library used to implement the International Brain Laboratory data pipeline. Currently in active development.
The library is currently 2 main modules:
-   **brainbox**: neuroscience analysis oriented library
-   **ibllib**: general purpose library containing I/O, signal processing and IBL data pipelines utilities.

[Release Notes here](CHANGELOG.md)

## Requirements
**OS**: Only tested on Linux. Windows and Mac may work, but are not supported.

**Python Module**: Python 3.10 or higher, Python 3.12 recommended

## Installation, documentation and examples

Installation: https://docs.internationalbrainlab.org/02_installation.html
Documentation and examples: https://docs.internationalbrainlab.org

## Contribution and development practices
See https://docs.internationalbrainlab.org/09_contribution.html

We use Semantic Versioning.

Before committing to your branch:
-   check formating `ruff check`
-   apply formating `ruff format`
-   run tests `python -m unittest discover`

Pull request to `develop` or `main`.
