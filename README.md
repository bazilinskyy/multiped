# Perceived crossing risk in multipedestrian encounters with automated vehicles

[![Python](https://img.shields.io/badge/python-3.9.11-blue.svg)](https://www.python.org/downloads/release/python-3911/)
[![Package manager: uv](https://img.shields.io/badge/package%20manager-uv-green)](https://docs.astral.sh/uv/)
[![Unity](https://img.shields.io/badge/Unity-2022.3.5f1-black)](https://unity.com/releases/editor/whats-new/2022.3.5)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-lightgrey.svg)](LICENSE)
[![Paper DOI](https://img.shields.io/badge/paper%20DOI-10.1080%2F19439962.2026.2777426-red)](https://doi.org/10.1080/19439962.2026.2777426)
[![Data DOI](https://img.shields.io/badge/data%20DOI-10.4121%2F586a7127--0616--41da--9074--1476b764e587-blue)](https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587)

This repository contains the virtual reality (VR) environment and the analysis code of the study

> **Perceived crossing risk in multipedestrian encounters with automated vehicles: Vehicle yielding, eHMI, and pedestrian configuration**
> Md Shadab Alam, Debargha Dey, Marieke H. Martens and Pavlo Bazilinskyy
> *Journal of Transportation Safety & Security* (2026). [doi.org/10.1080/19439962.2026.2777426](https://doi.org/10.1080/19439962.2026.2777426)

Pedestrians often wait at the kerb next to other people, but most research on how automated vehicles (AVs) communicate with pedestrians has studied one pedestrian at a time. With two pedestrians, it may be unclear which one a stopping vehicle, or its external human–machine interface (eHMI), is responding to. In this VR experiment, 50 participants stood next to a virtual pedestrian (the *avatar*) while an AV approached, and held a trigger whenever starting to cross felt unsafe.

<p align="center">
  <img src="media/street_view.jpg" alt="The virtual street with the two pedestrians and the automated vehicle" width="100%">
  <br><em>The virtual street: the participant and a virtual pedestrian wait at the kerb as an automated vehicle approaches.</em>
</p>

<p align="center">
  <a href="https://doi.org/10.1080/19439962.2026.2777426"><img src="https://img.shields.io/badge/Paper-JTSS%202026-d73a49?style=for-the-badge" alt="Paper"></a>
  <a href="https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587"><img src="https://img.shields.io/badge/Dataset-4TU.ResearchData-1f6feb?style=for-the-badge" alt="Dataset"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Results-interactive%20figures-2da44e?style=for-the-badge" alt="Results"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick%20start-run%20the%20analysis-8250df?style=for-the-badge" alt="Quick start"></a>
  <a href="#vr-environment-unity"><img src="https://img.shields.io/badge/Unity-VR%20environment-black?style=for-the-badge" alt="Unity"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-this%20work-orange?style=for-the-badge" alt="Cite"></a>
</p>

<p align="center">
  <a href="#the-study-at-a-glance">Study at a glance</a> ·
  <a href="#the-experiment">Experiment</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#data">Data</a> ·
  <a href="#running-the-analysis">Analysis</a> ·
  <a href="#vr-environment-unity">Unity</a> ·
  <a href="#all-figures">All figures</a> ·
  <a href="#frequently-asked-questions">FAQ</a>
</p>

> [!TIP]
> Every plot in this README is clickable and opens an interactive version (hover for values, zoom, hide groups by clicking the legend). Sections marked with ▸ expand when clicked.

### Quick start

```bash
git clone https://github.com/bazilinskyy/multiped && cd multiped
uv sync --frozen
cp default.config config   # required: then set the data paths in config, see "Running the analysis"
uv run python analysis.py
```

## Citation

If you use the code, the VR environment or the data, please cite the paper and, if you use the data, the dataset as well. GitHub's **Cite this repository** button (in the right-hand panel) gives the same citations from [`CITATION.cff`](CITATION.cff).

| | DOI |
|---|---|
| **Paper** | [10.1080/19439962.2026.2777426](https://doi.org/10.1080/19439962.2026.2777426) |
| **Supplementary material and data (4TU.ResearchData)** | [10.4121/586a7127-0616-41da-9074-1476b764e587](https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587) |

**Paper (APA)**

> Alam, M. S., Dey, D., Martens, M. H., & Bazilinskyy, P. (2026). Perceived crossing risk in multipedestrian encounters with automated vehicles: Vehicle yielding, eHMI, and pedestrian configuration. *Journal of Transportation Safety & Security*, 1–33. https://doi.org/10.1080/19439962.2026.2777426

**Supplementary material and data (APA)**

> Alam, M. S., Dey, D., Martens, M. H., & Bazilinskyy, P. (2026). *Supplementary material for "Perceived crossing risk in multipedestrian encounters with automated vehicles: Vehicle yielding, eHMI, and pedestrian configuration"* [Data set]. 4TU.ResearchData. https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{alam2026multiped,
  title   = {Perceived crossing risk in multipedestrian encounters with automated vehicles: Vehicle yielding, {eHMI}, and pedestrian configuration},
  author  = {Alam, Md Shadab and Dey, Debargha and Martens, Marieke H. and Bazilinskyy, Pavlo},
  journal = {Journal of Transportation Safety \& Security},
  year    = {2026},
  pages   = {1--33},
  doi     = {10.1080/19439962.2026.2777426},
  url     = {https://doi.org/10.1080/19439962.2026.2777426}
}

@misc{alam2026multiped_data,
  title     = {Supplementary material for ``Perceived crossing risk in multipedestrian encounters with automated vehicles: Vehicle yielding, {eHMI}, and pedestrian configuration''},
  author    = {Alam, Md Shadab and Dey, Debargha and Martens, Marieke H. and Bazilinskyy, Pavlo},
  publisher = {4TU.ResearchData},
  year      = {2026},
  doi       = {10.4121/586a7127-0616-41da-9074-1476b764e587},
  url       = {https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587}
}
```

</details>

## The study at a glance

| | |
|---|---|
| **Participants** | 50 (28 male, 21 female, 1 undisclosed; mean age 28.30 years, SD = 7.30); 2,000 main trials, none excluded |
| **Design** | 2 × 2 × 2 × 5 within-participant: vehicle yielding (yielding, non-yielding) × eHMI (off, on) × pedestrian configuration (avatar first, participant first) × distance between the pedestrians (2, 4, 6, 8, 10 m) |
| **Trials** | 2 practice trials, then 40 main trials (each condition once) in a different random order for each participant |
| **Main measure** | Perceived crossing risk: the percentage of the last 5 s before the AV passed the participant during which the participant held the trigger (felt it was unsafe to start crossing) |
| **Other measures** | Head orientation, three ratings after each trial (Q1–Q3, 0–100) and pre- and post-experiment questionnaires |
| **Apparatus** | Meta Quest 3 head-mounted display and controller, Unity 2022.3.5f1, head and trigger data recorded at 50 Hz |

## The experiment

### The virtual street

The VR environment was adapted from the open-source simulator of [Dey et al. (2021)](https://doi.org/10.1145/3409118.3475129). The AV (a Toyota Prius model) approached from the participant's left along the kerb-side lane.

<p align="center">
  <img src="media/participant.jpg" alt="Participant wearing the Meta Quest 3 in the laboratory" height="320">
  <br><em>A participant with the Meta Quest 3 head-mounted display and controller at the starting position.</em>
</p>

<p align="center">
  <img src="media/street_top_view.png" alt="Top view of the virtual street with the AV path, braking onset and stopping position" width="85%">
</p>
<p align="center"><em>Top view: where the AV, the participant and the avatar started (here 6 m apart). The yellow line is the AV's path. In yielding trials, the AV began braking 43 m before the first pedestrian and stopped 3 m before them.</em></p>

### The eHMI

The eHMI was a cyan light bar (RGB 0, 255, 255) on the front bumper. In non-yielding trials it was lit steadily. In yielding trials it switched to an animation moving inwards from both ends when braking began, kept animating while the AV slowed down and stood still, and returned to steady cyan when the AV drove off. When the eHMI was off, the light bar stayed dark.

<p align="center">
  <img src="media/ehmi_steady.png" alt="Steady cyan eHMI" width="42%">
  &nbsp;
  <img src="media/ehmi_yielding.png" alt="Yielding eHMI animation moving inwards" width="42%">
</p>
<p align="center"><em>Left: steady light bar (driving). Right: animation moving inwards from both ends (yielding).</em></p>

### Pedestrian configurations

The participant stood either first in the AV's path, with the avatar further along the road (**participant first, PF**), or second, behind the avatar (**avatar first, AF**). In yielding trials, the AV always braked and stopped relative to the first position, so in PF trials it stopped in front of the participant and in AF trials in front of the avatar.

<p align="center">
  <img src="media/configurations.png" alt="The two pedestrian configurations seen from above" width="80%">
</p>

### What happens in a trial

The AV followed the same scripted motion in every trial with the same vehicle behaviour, so all vehicle events happened at fixed times (seconds after the start of the trial):

| Event | Non-yielding | Yielding |
|---|---|---|
| Braking onset (43 m before the first position) | – | 5.76 |
| Standstill (3 m before the first position) | – | 11.00 |
| Drive-off | – | 14.00 |
| AV passes the first position | 9.58 | 14.92 |
| AV passes the second position, *d* = 2 / 4 / 6 / 8 / 10 m | 9.72 / 9.86 / 10.00 / 10.14 / 10.28 | 15.20 / 15.36 / 15.50 / 15.64 / 15.80 |

In non-yielding trials, the AV did not slow down and passed the pedestrians at 50 km/h. In yielding trials, it covered the 40 m between braking onset and standstill in 5.24 s, stood still for 3.00 s and then drove off. The animations below show both behaviours with the eHMI on (participant first, 8 m between the pedestrians). They are schematic illustrations based on these event times, not recordings from the simulator.

[![vehicle_event_timeline](figures/vehicle_event_timeline.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/vehicle_event_timeline.html)
*Timeline of a trial with the eHMI on: what the AV did and what the eHMI showed. Click to open the interactive version and hover over a phase for its exact times.*

<p align="center">
  <img src="media/trial_yielding_ehmi.gif" alt="Schematic animation of a yielding trial with the eHMI on" width="90%">
  <br><em>Yielding AV with the eHMI on</em>
</p>
<p align="center">
  <img src="media/trial_non_yielding_ehmi.gif" alt="Schematic animation of a non-yielding trial with the eHMI on" width="90%">
  <br><em>Non-yielding AV with the eHMI on</em>
</p>

### Procedure

Participants held the trigger whenever they felt it was not safe to start crossing and released it when they felt safe, as often as they wished. They were told to stay on the pavement, and the avatar never left the kerb. After each trial, they answered three questions on 0–100 sliders:

- **Q1:** How much did the behaviour of the other pedestrian influence your decision to cross the road?
- **Q2:** How much did the distance between you and the other pedestrian affect your decision to cross the road?
- **Q3:** How well did you understand the intention of the vehicle?

<p align="center">
  <img src="media/procedure.png" alt="Procedure of the experiment" width="85%">
</p>

## Main results

| Question | Finding |
|---|---|
| Does a yielding AV feel safer? | Yes. Perceived crossing risk was 38.71 to 52.66 percentage points lower when the AV yielded. |
| Does the eHMI help? | Only when the AV yielded, and clearly so only when the participant stood first: 9.32 percentage points lower (4.34 percentage points and not significant when the avatar stood first). The direct test of this difference between the configurations was only weakly supported. |
| Does it matter who stands first? | With a yielding AV and no eHMI, perceived crossing risk was 7.96 percentage points higher when the participant stood first. |
| Does the distance between the pedestrians matter? | No consistent effect. |

eHMIs should therefore be evaluated with a clear vehicle movement and in situations where the AV could be responding to more than one pedestrian. See the paper for the full statistical analysis.

[![perceived_crossing_risk](figures/perceived_unsafety_common_window_full_factorial.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/perceived_unsafety_common_window_full_factorial.html)
*Perceived crossing risk in the five seconds before the AV passed the participant, by distance between the pedestrians, vehicle yielding, eHMI and pedestrian configuration. Points are means of the participants' percentages; error bars are 95% confidence intervals across participants.*

[![head_heading](figures/head_heading_event_aligned_95ci.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/head_heading_event_aligned_95ci.html)
*Head turn to the left or right relative to the moment the AV passed the participant (time zero). Lines are participant means averaged over eHMI and distance; shaded areas are 95% confidence intervals across participants. Negative values mean that the head turned to the left, towards the approaching AV. Markers along the bottom of each panel show the 100-ms bins in which a paired t-test comparing PF with AF trials gave an uncorrected p < 0.001.*

Ratings after each trial (click a figure to open it):

<table>
  <tr>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/behaviour_of_the_other_pedestrian.html"><img src="figures/behaviour_of_the_other_pedestrian.png" alt="Q1"></a><br><b>Q1</b>: influence of the other pedestrian's behaviour</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/distance_between_pedestrian.html"><img src="figures/distance_between_pedestrian.png" alt="Q2"></a><br><b>Q2</b>: influence of the distance between the pedestrians</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/intention_of_the_vehicle.html"><img src="figures/intention_of_the_vehicle.png" alt="Q3"></a><br><b>Q3</b>: understanding of the vehicle's intention</td>
  </tr>
</table>

More interactive figures:

<table>
  <tr>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/crossing_risk_full_factorial_legend_eHMI.html"><img src="figures/crossing_risk_full_factorial_legend_eHMI.png" alt="eHMI comparison"></a><br>Perceived crossing risk, eHMI off versus on</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/crossing_risk_full_factorial_legend_yielding.html"><img src="figures/crossing_risk_full_factorial_legend_yielding.png" alt="Yielding comparison"></a><br>Perceived crossing risk, yielding versus non-yielding</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/head_heading_passage_summary_95ci.html"><img src="figures/head_heading_passage_summary_95ci.png" alt="Head heading at passage"></a><br>Head heading when the AV passed</td>
  </tr>
  <tr>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/equivalence_near_vs_far_crossing_risk.html"><img src="figures/equivalence_near_vs_far_crossing_risk.png" alt="Equivalence test"></a><br>Near versus far distance: equivalence test</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_all_y.html"><img src="figures/kp_all_y.png" alt="Trigger over time, yielding"></a><br>Trigger pressed over time, yielding trials</td>
    <td width="33%" align="center"><a href="https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_all_ny.html"><img src="figures/kp_all_ny.png" alt="Trigger over time, non-yielding"></a><br>Trigger pressed over time, non-yielding trials</td>
  </tr>
</table>

All other figures are listed under [All figures](#all-figures).

## Data

The anonymised participant data, the questionnaires, the information given to participants and a copy of the code are available on 4TU.ResearchData:

**4TU.ResearchData: [https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587](https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587)**

The download contains:

| Path | Content |
|---|---|
| `data/participant_response/Participant_<n>/` | One folder per participant (Participant_1 to Participant_50), described below |
| `data/intake-questionnaire.csv` | Pre-experiment questionnaire |
| `data/post-questionnaire.csv` | Post-experiment questionnaire |
| `instructions to participants.pdf`, `intake questionnaire.pdf`, `post-experiment questionnaire.pdf` | Study materials |

Each participant folder contains 44 CSV files:

| File | Content |
|---|---|
| `baseline_1.csv`, `baseline_2.csv` | The two practice trials, in the same format as the main trials |
| `video_1.csv` … `video_40.csv` | The 40 main trials. Each file has one row per sample (50 Hz) with the position, rotation, velocity and acceleration of the head-mounted display, both eyes and both controllers, the controller button states and the trigger value (`TriggerValueRight`, 0–1). The trial ID (`video_<n>`) refers to the condition in `mapping.csv`, not to the order in which the trial was shown |
| `Participant_<n>_<YYYYMMDD>_<HHMMSS>.csv` | The participant's answers to Q1–Q3. One row per trial, in the order in which the trials were shown (2 practice trials, then the 40 main trials), with four columns and no header row: trial ID, Q1, Q2 and Q3 (each 0–100). The date and time in the file name are when the session started |
| `Participant_<n>_mapping.csv` | The trial list in the order in which this participant saw the trials (practice trials first, then the 40 main trials in this participant's random order). It has the same columns as the first ten columns of `mapping.csv` |

`mapping.csv` in this repository describes the 42 trials (`baseline_1`, `baseline_2`, `video_1` … `video_40`): vehicle yielding (`yielding`), eHMI (`eHMIOn`), distance level (`distPed`, 1–5 = 2–10 m), configuration (`camera`: 0 = avatar first, 1 = participant first), which pedestrian model in the Unity scene was shown as the avatar (`p1`, `p2`: 1 = shown), the trial length in milliseconds (`video_length`: 11,000 for non-yielding and 18,000 for yielding trials) and the vehicle events logged by the simulator. The `group` column is not used.

## Running the analysis

The code was tested with **Python 3.9.11** and the [`uv`](https://docs.astral.sh/uv/) package manager.

**1. Install `uv`**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell): `irm https://astral.sh/uv/install.ps1 | iex`. If you already have Python and pip: `pip install uv`.

**2. Clone the repository and install the dependencies**

```bash
git clone https://github.com/bazilinskyy/multiped
cd multiped
uv python install 3.9.11
uv sync --frozen
```

`uv sync` creates `.venv` in the project folder and installs the exact versions in `uv.lock`.

**3. Download the data** from [4TU.ResearchData](https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587) and note where you saved it.

**4. Create your `config` file.** The analysis reads its settings only from a file called `config` in the repository folder; it does not run without it. `default.config` is the template: copy it to `config` and make all changes in `config`, never in `default.config`.

```bash
cp default.config config
```

On Windows (PowerShell): `Copy-Item default.config config`. Then open `config` and set the paths to the data:

```json
"data": "<download folder>/data/participant_response",
"intake_questionnaire": "<download folder>/data/intake-questionnaire.csv",
"post_experiment_questionnaire": "<download folder>/data/post-questionnaire.csv",
```

> [!IMPORTANT]
> If there is no `config` file, the analysis stops with the message "Config file config not found." Any change to the settings (paths, thresholds, bin widths and so on) must be made in `config`; changes made only in `default.config` have no effect. `config` must contain every setting listed in `default.config`.

**5. Run the analysis**

```bash
uv run python analysis.py
```

The first run reads all participant files and saves them to a cache (`processed_data_cache`), so later runs are much faster. Statistics are written to `_output/statistics/` and figures to `figures/` (PNG, EPS and interactive HTML).

### Configuration

Set these in `config` (copied from `default.config`, see step 4).

| Parameter | Meaning |
|---|---|
| `mapping` | CSV file describing the trials (`mapping.csv`) |
| `data` | Folder with one subfolder per participant |
| `intake_questionnaire`, `post_experiment_questionnaire` | Questionnaire CSV files |
| `output` | Folder for statistics and intermediate files (`_output`) |
| `figures` | Folder for the final figures (`figures`) |
| `processed_data_cache` | Pickle file with all processed participant data; later runs read only this file unless `always_analyse` is true |
| `always_analyse` | If true, ignore the cache and process the raw data again |
| `primary_trigger_threshold` | Trigger value above which a sample counts as unsafe in the main analysis (0.1); it must also be listed in `trigger_threshold` |
| `trigger_threshold` | All thresholds analysed (0.05, 0.1 and 0.5; the others are robustness checks) |
| `kp_resolution` | Bin width (ms) of the trigger data (100) |
| `yaw_resolution` | Bin width (ms) of the head-orientation data (100) |
| `smoothen_signal`, `freq`, `mincutoff`, `beta` | Settings of the One Euro filter used to smooth the head-orientation signal |
| `participant_bootstrap_resamples`, `participant_bootstrap_seed`, `participant_bootstrap_minimum_success_rate` | Settings of the participant bootstrap of the main model (2,000 resamples) |
| `p_value` | Significance threshold for the exploratory pointwise tests (0.001) |
| `plotly_template`, `font_family`, `font_size` | Appearance of the figures |
| `open_figures_in_browser` | If true, every saved figure is also opened in a browser |

### Vehicle event times

The AV's motion was the same in every trial with the same vehicle behaviour, so the vehicle events happened at fixed times. The event times logged in `mapping.csv` scatter slightly because the simulator sampled the AV's speed only every 0.5 s and checked passages once per 20-ms physics step. Before any analysis, `human_analysis/utils/vehicle_events.py` therefore replaces them with the fixed schedule in the [table above](#what-happens-in-a-trial) (braking onset 5.76 s, standstill 11.00 s, drive-off 14.00 s, passage of the first position 9.58 s or 14.92 s). All analysis windows are based on these times.

### Main outputs in `_output/statistics/`

| File | Content |
|---|---|
| `common_window_primary_*` | Main model of perceived crossing risk (marginal binomial model with participant-clustered standard errors), predicted values, contrasts and term-wise Wald tests |
| `common_window_primary_participant_bootstrap_*` | Participant bootstrap of the main model |
| `common_window_participant_level_paired_contrasts.csv`, `common_window_trial_level_vs_primary_contrasts.csv` | Robustness checks that do not treat the 100-ms bins as independent |
| `common_window_animation_exposure_learning_*` | Learning analysis based on the number of earlier yielding-eHMI trials |
| `*_window_participant_first_*` | Analyses of yielding participant-first trials in windows linked to braking onset, standstill and drive-off |
| `rating_models_random_intercept_coefficients.csv` | Linear mixed models of Q1–Q3 |
| `presentation_order_*` | Spread of the conditions over the random trial order |
| `vehicle_event_timing_summary.csv` | The vehicle event schedule used in the analyses, next to the raw simulator log |

## VR environment (Unity)

The Unity project is in [`multiped-unity/`](multiped-unity). Open it with **Unity 2022.3.5f1**; the experiment scene is `Assets/Scenes/Environment.unity`, and the AV motion, the eHMI and the event log are controlled by `Assets/Prefabs/Sander Assets/Scripts/CarMovement.cs`. The experiment ran on a Windows PC with the Meta Quest 3 connected through Meta Quest Link.

### Car script: the version used in the study and an updated version

The car script in the Unity project, `CarMovement.cs`, is the version used in the experiment and in all analyses. It keeps the vehicle motion of the simulator of Dey et al. (2021) unchanged.

An updated version for future studies is provided separately in [`unity_variants/CarMovement_constant_motion.cs`](unity_variants/CarMovement_constant_motion.cs). It was **not** used in this study. To use it, replace `Assets/Prefabs/Sander Assets/Scripts/CarMovement.cs` with it (keep the file name `CarMovement.cs`). The vehicle event times then differ from those in this README and in the paper.

| | Used in this study (`CarMovement.cs`) | Updated version (`unity_variants/`) |
|---|---|---|
| How the motion is defined | The car follows a fixed path, with its speed set by curves drawn in Unity | The car's speed is calculated from set values (speed, acceleration, deceleration) |
| Non-yielding AV | Passes the pedestrians at 50 km/h without slowing down, 9.58 s after the start | Starts from standstill, reaches 50 km/h after 1.25 s (40 km/h per second) and then keeps exactly 50 km/h |
| Yielding AV: braking | Brakes over 40 m in 5.24 s (mean 2.65 m/s²); the deceleration varies during braking | Starts from standstill like the non-yielding AV, drives at 50 km/h, then brakes at a constant 2.4 m/s² (40.19 m in 5.79 s) |
| Yielding AV: standstill and drive-off | Stops at 11.00 s, drives off at 14.00 s | Stands still for exactly 3 s, then drives off at 2 m/s² |
| Event log | Stopping and driving off are detected from a speed estimate updated every 0.5 s, so logged times can lag by up to 0.5 s | Every event is logged at its exact time |

## Repository structure

```
multiped/
├── analysis.py              # Entry point: runs the whole analysis
├── human_analysis/          # Analysis package
│   ├── advanced_statistics/ # Main model, robustness checks, learning, rating models
│   ├── head_heading/        # Head-orientation features
│   ├── helper_parts/        # Reading the trial files, trigger and head data, plots
│   ├── plotting/            # Figure helpers
│   └── utils/               # Including the vehicle event schedule (vehicle_events.py)
├── common.py, custom_logger.py, logmod.py, helper.py, stats.py, processed_cache.py
├── mapping.csv              # Description of the 42 trials and the simulator's event log
├── default.config           # Default settings (copy to `config` and edit)
├── figures/                 # Figures (PNG, EPS and interactive HTML)
├── media/                   # README images and animations (make_gifs.py and make_timeline.py draw them)
├── multiped-unity/          # Unity project of the VR environment (as used in the study)
├── unity_variants/          # Updated car script for future studies (not used in this study)
├── pyproject.toml, uv.lock  # Python dependencies
└── LICENSE
```

## All figures

Click a figure to open its interactive version. AF = avatar first, participant second; PF = participant first, avatar second.

<details>
<summary><b>Perceived crossing risk: other views and exploratory analyses</b></summary>

[![crossing_risk_legend_yielding](figures/crossing_risk_full_factorial_legend_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/crossing_risk_full_factorial_legend_yielding.html)
Perceived crossing risk by distance, with vehicle yielding in the legend and panels for eHMI and configuration.

[![crossing_risk_legend_eHMI](figures/crossing_risk_full_factorial_legend_eHMI.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/crossing_risk_full_factorial_legend_eHMI.html)
Perceived crossing risk by distance, with the eHMI in the legend and panels for vehicle yielding and configuration.

[![near_minus_far](figures/near_minus_far_crossing_risk_vs_Q123.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/near_minus_far_crossing_risk_vs_Q123.html)
Differences between near (2–4 m) and far (8–10 m) distances for perceived crossing risk and Q1–Q3, for each combination of vehicle yielding, eHMI and configuration.

[![equivalence_near_far](figures/equivalence_near_vs_far_crossing_risk.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/equivalence_near_vs_far_crossing_risk.html)
Equivalence test of the near (2–4 m) versus far (8–10 m) difference in perceived crossing risk, overall and for each combination of eHMI and configuration.

[![within_between](figures/within_between_crossing_risk_coefficients.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/within_between_crossing_risk_coefficients.html)
Within-participant and between-participant links between perceived crossing risk and Q1–Q3.

[![trigger_features_distance](figures/trigger_feature_distance_profiles.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/trigger_feature_distance_profiles.html)
Other trigger measures (peak, area under the curve, number of switches, first-press latency, unsafe proportion) by distance.

[![trigger_features_model](figures/trigger_feature_model_coefficients.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/trigger_feature_model_coefficients.html)
Mixed-model coefficients for the other trigger measures.

[![heatmap](figures/heatmap.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/heatmap.html)
Heatmap of the trigger responses by vehicle yielding, eHMI and distance.

</details>

<details>
<summary><b>Trigger responses over time</b></summary>

Percentage of trials in which the trigger was pressed, over the course of the trial.

[![kp_all_y](figures/kp_all_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_all_y.html)
Yielding trials.

[![kp_all_ny](figures/kp_all_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_all_ny.html)
Non-yielding trials.

[![kp_e1_y](figures/kp_e1_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_e1_y.html)
Yielding trials, eHMI on.

[![kp_e0_y](figures/kp_e0_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_e0_y.html)
Yielding trials, eHMI off.

[![kp_e1_ny](figures/kp_e1_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_e1_ny.html)
Non-yielding trials, eHMI on.

[![kp_e0_ny](figures/kp_e0_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_e0_ny.html)
Non-yielding trials, eHMI off.

[![kp_p1_e1_y](figures/kp_p1_e1_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p1_e1_y.html)
AF, yielding, eHMI on.

[![kp_p1_e0_y](figures/kp_p1_e0_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p1_e0_y.html)
AF, yielding, eHMI off.

[![kp_p1_e1_ny](figures/kp_p1_e1_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p1_e1_ny.html)
AF, non-yielding, eHMI on.

[![kp_p1_e0_ny](figures/kp_p1_e0_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p1_e0_ny.html)
AF, non-yielding, eHMI off.

[![kp_p2_e1_y](figures/kp_p2_e1_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p2_e1_y.html)
PF, yielding, eHMI on.

[![kp_p2_e0_y](figures/kp_p2_e0_y.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p2_e0_y.html)
PF, yielding, eHMI off.

[![kp_p2_e1_ny](figures/kp_p2_e1_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p2_e1_ny.html)
PF, non-yielding, eHMI on.

[![kp_p2_e0_ny](figures/kp_p2_e0_ny.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/kp_p2_e0_ny.html)
PF, non-yielding, eHMI off.

</details>

<details>
<summary><b>Head orientation</b></summary>

[![head_heading_passage_summary](figures/head_heading_passage_summary_95ci.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/head_heading_passage_summary_95ci.html)
Head heading at the moment the AV passed the participant, by vehicle yielding, eHMI and configuration, averaged over distance. Error bars are 95% confidence intervals across participants.

[![yaw_y](figures/all_yaw_values_with_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/all_yaw_values_with_yielding.html)
Head heading over the trial, yielding trials.

[![yaw_ny](figures/all_yaw_values_without_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/all_yaw_values_without_yielding.html)
Head heading over the trial, non-yielding trials.

[![yaw_e1_y](figures/yaw_eHMI_on_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_eHMI_on_yielding.html)
Yielding, eHMI on.

[![yaw_e0_y](figures/yaw_eHMI_off_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_eHMI_off_yielding.html)
Yielding, eHMI off.

[![yaw_e1_ny](figures/yaw_eHMI_on_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_eHMI_on_non-yielding.html)
Non-yielding, eHMI on.

[![yaw_e0_ny](figures/yaw_eHMI_off_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_eHMI_off_non-yielding.html)
Non-yielding, eHMI off.

[![yaw_af_e1_y](figures/yaw_first_eHMI_on_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_first_eHMI_on_yielding.html)
AF, yielding, eHMI on.

[![yaw_af_e0_y](figures/yaw_first_eHMI_off_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_first_eHMI_off_yielding.html)
AF, yielding, eHMI off.

[![yaw_af_e1_ny](figures/yaw_first_eHMI_on_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_first_eHMI_on_non-yielding.html)
AF, non-yielding, eHMI on.

[![yaw_af_e0_ny](figures/yaw_first_eHMI_off_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_first_eHMI_off_non-yielding.html)
AF, non-yielding, eHMI off.

[![yaw_pf_e1_y](figures/yaw_second_eHMI_on_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_second_eHMI_on_yielding.html)
PF, yielding, eHMI on.

[![yaw_pf_e0_y](figures/yaw_second_eHMI_off_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_second_eHMI_off_yielding.html)
PF, yielding, eHMI off.

[![yaw_pf_e1_ny](figures/yaw_second_eHMI_on_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_second_eHMI_on_non-yielding.html)
PF, non-yielding, eHMI on.

[![yaw_pf_e0_ny](figures/yaw_second_eHMI_off_non-yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_second_eHMI_off_non-yielding.html)
PF, non-yielding, eHMI off.

[![yaw_hist_af](figures/yaw_hist_can_see.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_hist_can_see.html)
Distribution of head heading in AF trials.

[![yaw_hist_pf](figures/yaw_hist_cannot_see.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_hist_cannot_see.html)
Distribution of head heading in PF trials.

[![yaw_hist_distance](figures/yaw_hist_cam_dist.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/yaw_hist_cam_dist.html)
Distribution of head heading by configuration and distance.

</details>

<details>
<summary><b>Ratings after each trial (Q2, other views)</b></summary>

[![Q2_full_factorial](figures/Q2_full_factorial.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/Q2_full_factorial.html)
Q2 by distance, vehicle yielding, eHMI and configuration.

[![Q2_legend_yielding](figures/Q2_full_factorial_legend_yielding.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/Q2_full_factorial_legend_yielding.html)
Q2 by distance, with vehicle yielding in the legend.

[![Q2_legend_eHMI](figures/Q2_full_factorial_legend_eHMI.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/Q2_full_factorial_legend_eHMI.html)
Q2 by distance, with the eHMI in the legend.

</details>

<details>
<summary><b>Participants and questionnaires</b></summary>

[![age](figures/age.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/age.html)
Age.

[![gender](figures/gender_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/gender_intake.html)
Gender.

[![consent](figures/consent_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/consent_intake.html)
Consent.

[![instructions](figures/instructions_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/instructions_intake.html)
Understanding of the instructions.

[![seeing_aids](figures/seeing_aids_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/seeing_aids_intake.html)
Use of glasses or contact lenses.

[![hearing](figures/hearing_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/hearing_intake.html)
Hearing problems.

[![vr_experience](figures/vr_exp_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/vr_exp_intake.html)
Experience with VR.

[![transport](figures/transport_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/transport_intake.html)
Main mode of transport.

[![comfort_traffic](figures/comfort_traffic_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/comfort_traffic_intake.html)
Comfort when walking in dense traffic.

[![ped_reduces_crossing](figures/ped_reduces_crossing_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/ped_reduces_crossing_intake.html)
Effect of other pedestrians on willingness to cross.

[![road_user_comm](figures/road_user_comm_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/road_user_comm_intake.html)
Wish to communicate with other road users when crossing.

[![trust_av_intake](figures/trust_av_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/trust_av_intake.html)
Trust in automated versus manually driven cars before the experiment.

[![driving_freq](figures/driving_freq_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/driving_freq_intake.html)
Driving frequency in the last 12 months.

[![driving_km](figures/driving_km_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/driving_km_intake.html)
Kilometres driven in the last 12 months.

[![licence_age](figures/licence_age.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/licence_age.html)
Age at first driving licence.

[![accidents](figures/accidents_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/accidents_intake.html)
Accidents in the last 3 years.

[![speed_motorway](figures/speed_motorway_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/speed_motorway_intake.html)
Disregarding the speed limit on motorways.

[![speed_residential](figures/speed_residential_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/speed_residential_intake.html)
Disregarding the speed limit on residential roads.

[![tailgating](figures/tailgating_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/tailgating_intake.html)
Driving too close to the car in front.

[![racing_lights](figures/racing_lights_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/racing_lights_intake.html)
Racing away from traffic lights.

[![horn](figures/horn_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/horn_intake.html)
Sounding the horn to show annoyance.

[![driver_anger](figures/driver_anger_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/driver_anger_intake.html)
Showing hostility towards a particular type of driver.

[![mobile_phone](figures/mobile_phone_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/mobile_phone_intake.html)
Using a mobile phone without a hands-free kit while driving.

[![not_obstacle](figures/not_obstacle_intake.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/not_obstacle_intake.html)
Trying not to be an obstacle for other drivers.

[![ped_influence_post](figures/ped_influence_post.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/ped_influence_post.html)
After the experiment: influence of the other pedestrian on willingness to cross.

[![car_type_effect_post](figures/car_type_effect_post.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/car_type_effect_post.html)
After the experiment: effect of the type of car (with or without eHMI) on crossing decisions.

[![trust_av_post](figures/trust_av_post.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/trust_av_post.html)
Trust in automated versus manually driven cars after the experiment.

[![stress](figures/stress.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/stress.html)
Stress during the experiment.

[![anxiety](figures/anxiety.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/anxiety.html)
Anxiety during the experiment.

[![realism](figures/realism.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/realism.html)
Realism of the experiment.

[![overall_experience](figures/overall_experience.png)](https://htmlpreview.github.io/?https://github.com/bazilinskyy/multiped/blob/main/figures/overall_experience.html)
Overall experience.

</details>

## Frequently asked questions

<details>
<summary><b>What do AF and PF mean?</b></summary>

AF (avatar first) means the virtual pedestrian stood first in the AV's path and the participant stood behind them, further along the road. PF (participant first) means the participant stood first. In yielding trials, the AV always stopped in front of whoever stood first.
</details>

<details>
<summary><b>What exactly is "perceived crossing risk"?</b></summary>

Participants held the controller trigger whenever they felt it was not safe to start crossing. Perceived crossing risk is the percentage of the last 5 s before the AV passed the participant during which the trigger was held (trigger value above 0.1). The analysis uses 100-ms bins, so each trial contributes 50 bins.
</details>

<details>
<summary><b>Which Unity car script should I use?</b></summary>

To reproduce the study, use the script in the Unity project (`CarMovement.cs`); it is the one used in the experiment. The updated script in `unity_variants/` is for future studies and changes the vehicle event times. See [Car script](#car-script-the-version-used-in-the-study-and-an-updated-version).
</details>

<details>
<summary><b>Are the animations in this README recordings of the simulator?</b></summary>

No. They are schematic illustrations drawn from the event times of the experiment (`media/make_gifs.py`). The photos and the eHMI images are taken from the simulator.
</details>

<details>
<summary><b>Where are the data and how do I connect them to the code?</b></summary>

Download them from [4TU.ResearchData](https://doi.org/10.4121/586a7127-0616-41da-9074-1476b764e587), copy `default.config` to `config` and set `data`, `intake_questionnaire` and `post_experiment_questionnaire` to the downloaded files. See [Running the analysis](#running-the-analysis).
</details>

<details>
<summary><b>The first run is slow. Is that normal?</b></summary>

Yes. The first run reads every participant file and saves the processed data to a cache (`processed_data_cache`). Later runs read only the cache unless `always_analyse` is `true`.
</details>

## Authors and contact

- **Md Shadab Alam**, Eindhoven University of Technology ([ORCID 0000-0001-9184-9963](https://orcid.org/0000-0001-9184-9963))
- **Debargha Dey**, Eindhoven University of Technology ([ORCID 0000-0001-9266-0126](https://orcid.org/0000-0001-9266-0126))
- **Marieke H. Martens**, Eindhoven University of Technology and TNO, Helmond ([ORCID 0000-0002-1661-7019](https://orcid.org/0000-0002-1661-7019))
- **Pavlo Bazilinskyy**, Eindhoven University of Technology ([ORCID 0000-0001-9565-8240](https://orcid.org/0000-0001-9565-8240))

The study was approved by the Ethics Review Board of Eindhoven University of Technology. For questions or suggestions, open an [issue](https://github.com/bazilinskyy/multiped/issues) or contact md_shadab_alam@outlook.com.
