# 2026 - ElectRA, the electrophysiological atlas of the mouse brain

[Download instructions, tag `2026_Q4_IBL_et_al_ElectRA`](https://int-brain-lab.github.io/iblenv/notebooks_external/data_download.html#Find-data-associated-with-a-release-or-publication)

This is the dataset associated with the publication [ElectRA, the electrophysiological atlas of the mouse brain](https://doi.org/10.64898/2026.12.12.773144).

ElectRA is an atlas of the electrophysiological features of the mouse brain, built from 1,049 Neuropixels probe insertions of the IBL. Its derived data (channel features, unit aggregates, histology tracks, probe details) are public in the `aggregates/atlas/` folder of the [IBL public bucket](https://registry.opendata.aws/ibl-brain-wide-map/). Most of its insertions are part of the [Brain Wide Map](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html). This release makes public the data of the other 323 insertions: most were left out of the Brain Wide Map because their session fails its behaviour criteria.

## Overview of the data

The release holds 323 insertions from 230 sessions, 108 mice and 12 laboratories: 21,298 datasets, about 17.5 TB. 289 of the insertions pass the atlas quality control. All sessions belong to the project `ibl_neuropixel_brainwide_01`.

* **Electrophysiology**, every insertion: the spike sorting used by the atlas, the raw AP and LF band data with their sync, and the session sync. Brain regions (channel, cluster and electrode site locations) are released only for the 76 insertions whose histology alignment is resolved.
* **Behaviour**, in the 199 sessions whose behaviour is not CRITICAL: trials and wheel. 170 of these sessions fail the Brain Wide Map behaviour criterion or the task QC: their trials are labelled with dataset QC `FAIL` and a data notice that gives the reason.
* **Video**, per camera, only when it can be synchronised with the task (577 of the 690 cameras): raw video, `camera.times` and [Lightning Pose](https://www.nature.com/articles/s41592-024-02319-1) pose estimates. 35 cameras were re-synchronised for this release (revision `2026-12-17` of `camera.times`). Cameras with dropped frames are labelled `WARNING`, with a data notice. DLC is not released.

## Data structure and download

The organisation of the data follows the standard IBL data structure. The following example lists the insertions of the release and loads the spike sorting of one of them.

```python
from one.api import ONE
from brainbox.io.one import SpikeSortingLoader

TAG = '2026_Q4_IBL_et_al_ElectRA'

one = ONE(base_url='https://openalyx.internationalbrainlab.org')
one.load_cache(tag=TAG)  # restrict searches to the datasets of the release

insertions = one.alyx.rest('insertions', 'list', tag=TAG)
print(f'{len(insertions)} insertions')

ssl = SpikeSortingLoader(pid=insertions[0]['id'], one=one)
spikes, clusters, channels = ssl.load_spike_sorting()
```

To go further, see:

* [The data structure guide](https://int-brain-lab.github.io/iblenv/notebooks_external/data_structure.html) to download an example session and learn the IBL data structure
* [The data download guide](https://int-brain-lab.github.io/iblenv/notebooks_external/data_download.html) to search for and download released datasets with ONE
* [The data-loading examples](https://int-brain-lab.github.io/iblenv/loading_examples.html) for specific loading functions

Note:

* The tag associated with this release is `2026_Q4_IBL_et_al_ElectRA`.
* Check the dataset QC and data notices before using behaviour or video data: the sessions of this release did not all pass the Brain Wide Map criteria.

## How to cite this dataset

If you use this dataset in your research, please cite:

* International Brain Laboratory *et al.* [ElectRA, the electrophysiological atlas of the mouse brain](https://doi.org/10.64898/2026.12.12.773144) (2026).
* If you use the Brain Wide Map recordings of the atlas, follow the citation guidance on the [Brain Wide Map data release page](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html#How-to-cite-this-dataset).

## Data release notes and changelog

### 2027 Q1: corrected spike times

Probe sync glitches: in 5 insertions (PL015 2022-02-18 probe00, PL015 2022-07-20 probe00, PL019 2022-04-22 probe00 and probe01, ibl_witten_13 2019-11-25 probe01), a glitch in the probe or nidq sync during the recording (dropped or duplicated sync pulses, a spurious pulse) broke the synchronisation from that point on: spike times after the glitch were off against behaviour by up to 17 s. The probe sync, `spikes.times` and `passingSpikes.table.pqt` were recomputed and released as revision `2026-12-21`, now the default. The previous files remain available under their earlier revision and carry a data notice. **If you analysed spike times of these insertions, clear your cache and reload them.** The details are in [this issue](https://github.com/int-brain-lab/lfpack/issues/8).

The dated tag `2027_Q1_IBL_et_al_ElectRA` holds the full release as of this update, the 2026 Q4 release included.

### 2026 Q4: initial release

Raw and processed electrophysiology, behaviour and synchronised video of the 323 atlas insertions that were in no earlier public release.
