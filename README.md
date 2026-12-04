# Dental Model Builder

A Windows desktop application for creating solid, hollow and horseshoe dental models from STL scans.

## What works in this MVP

- STL loading and interactive 3D preview
- duplicate/degenerate face cleanup and small-component removal
- automatic orientation from the dominant open scan boundary
- adjustable automatic horizontal trim with a safe non-planar boundary fallback
- flat base creation without fragile mesh booleans
- watertightness, connected-component, size, and volume checks
- stage-by-stage preview: loaded, cleaned, oriented, trimmed, and printable
- binary STL export
- CLI for repeatable batch tests

The desktop application also supports engraving, batch review, catalog backups and local gingival margin edits.
On Windows with 64-bit Python 3.13, the first tooth-guided build automatically installs DentalModelSeg,
its dependencies and verified model weights under the local application data directory. Allow several GB
for the download and installation. Later builds and application updates reuse that environment.
An existing project runtime or an explicit `DENTALMODELSEG_HOME` takes priority.

## Download and updates on Windows

Tagged releases build a per-user Windows installer. Open **File → הורדת גרסה עדכנית** to visit Releases.
Install 64-bit Python 3.13 with the Python launcher, then run `DentalModelBuilder-Setup.exe` with
Internet access to install the dependencies. Run a newer release's installer to update the Start Menu shortcut.
Select tooth-based trimming and create a model to start recognition setup. A supported NVIDIA GPU and
driver are required for GPU mode. CPU mode is available on other machines.

Install Python 3.13 (64-bit), download the source ZIP from GitHub, extract it and run
`run_app.ps1` in PowerShell. With Git installed, clone the repository instead,
then use `git pull --ff-only` and rerun the launcher for updates. After dependency changes run
`.\.venv\Scripts\python.exe -m pip install -e .` in the project folder.
Installing the Python package creates a Windows GUI launcher named `dental-model.exe` in the environment's Scripts directory.

## Local editing and regression checks

* On engraving failure, open the finished printable model, adjust the lettering and retry engraving in its panel.
  Standalone drafts can be reopened from the engraving drafts menu; Batch retains review artifacts.
* Build a tooth-guided scan with processing previews enabled. In the cut settings select the local margin tool
  and drag the yellow contour in a side view. The cyan guide previews the displacement. Release to rebuild with cached tooth recognition.
* In File, save an accepted model as a local reference case. Run
  `.\.venv\Scripts\python.exe -m dental_model_builder.regression` to rebuild your saved cases.
  Each case includes the prepared input mesh, settings and reference STL under the local application data directory.
  The check validates the exported mesh, hollow opening and requested engraving, then compares sampled surface
  distances in both directions and volume. Changes beyond 0.35 mm sampled distance or 2% volume are reported for review.

## Install and run

Python 3.11 or newer is required.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m dental_model_builder
```

Open a scan, keep **Full Base** selected, adjust base height or trim amount if
needed, choose **Create printable model**, inspect each processing stage, and
export only after the Model Check reports **Watertight**.

For batch processing:

```powershell
dental-model-cli input_scan.stl output_printable.stl --base-height 3 --trim-percentile 8
```

## Tests

```powershell
python -m pytest -q
```

The included tests use a deterministic synthetic dental-like open surface. Real
clinical validation still requires a representative, de-identified set of upper
and lower scanner exports. Keep those files outside source control unless their
data handling and consent requirements are known.

## Processing pipeline

1. **Cleanup:** remove invalid, duplicate, and degenerate geometry; discard tiny
   disconnected scan specks; normalize face winding.
2. **Orientation:** fit a plane to the dominant open boundary, select the side
   containing the anatomy as +Z, and stabilize the in-plane direction with PCA.
3. **Trim:** choose a robust height percentile, raised enough to clear the raw
   scan edge. If that plane would fragment the scan, preserve the original edge
   as a safe trim boundary and report the fallback.
4. **Base:** stitch every edge of the selected boundary to a projected bottom
   loop and triangulate the concave bottom plate.
5. **Validation:** report open edges, connected components, winding, dimensions,
   volume, and watertightness before export.

## Experimental automatic trim review

Run the same geometric review on one STL at a time. The command writes an
orientation reference and a two-sided preview in `make_solid_trial`.

```powershell
$env:PYTHONPATH = '.runtime-cache/cleanup-deps'
& .\.venv\Scripts\python.exe -m experiments.automatic_dental_review 'scans\input.stl' --prefix scan_review
```

1. **Prepare the scan.** Remove invalid geometry and small disconnected pieces,
   orient the scan, and fit a partial rotation to the estimated crown plane.
   Use a separate staging mesh to estimate the orientation. Trace the trim on
   the original cleaned scan.
2. **Trace the facial surface.** Seed the trace from spaced crown peaks, sample
   between them, and reject isolated, low peaks outside the arch. Look for a
   change in surface contour across neighboring sections. Red guides show
   supported transitions. Orange guides retain more material where the evidence
   is weak. Keep the extra anterior allowance and add up to 1 mm below supported
   gingival transitions.
3. **Check the proposed cut.** Connect nearby low points across short rises in
   the yellow line. Check both the height profile and the facial views. Then
   follow the scan's own U-shaped arch, selecting closer intersections when an
   outer ray hits a flap. Review visible gaps and turnbacks before cutting.
   If fewer than 100 of the 165 line samples are supported, the preview can
   still be inspected and the experimental cut command stops before export.
   To compare interrupted posterior traces on the same staging reference, run
   `crown_cut_line_preview` with `--automatic-facial-guides --facial-step-mm 0.25`
   and both `--recover-facial-contour` and `--recover-facial-mesh`. These options
   test a continuation along the connected section and then across nearby mesh
   edges, with a check against neighboring profiles. Review their results as
   proposed surface traces. A recovered trace can still have low confidence at
   the tooth-to-gingiva boundary.
4. **Cut the reviewed scan.** After review, use `crown_cut_line_preview` with the
   same input, `--reference make_solid_trial/scan_review_staging.ply`,
   `--automatic-facial-guides --retain-front-mm 1 --prefix scan_review --cut`.
   The export verifies connectivity and checks protected crown samples. Inspect
   any posterior flaps still attached to the retained scan before building a base.
5. **Build SOLID and HOLLOW.** Use `build_trimmed_scan_base --shorten-front` to
   reduce the anterior projection of the generated base while holding its floor
   height. Build HOLLOW with `approved_base_hollow`, testing the preferred 4 mm
   wall first and using 3 mm when 4 mm splits the bottom opening. Check the STL
   round-trip and confirm one continuous opening in sections close to the base.

### DentalModelSeg margin comparisons

In the desktop app, **Tooth-based trim** uses DentalModelSeg for **Full Base**
and **Hollow**. **Auto gingival margin** evaluates local margins between 4.5
and 6 mm from the same tooth recognition. Turn it off to set a fixed margin.
Choose **Cut comparison** to see the cut line and any purple regions requiring
review. When the model requires review, **Approve automatic cut** enables export.
Choose **Trimmed** to inspect the surface left by the cut.
The app saves recognition results locally and reuses them when changing the
margin, height, or wall thickness on the same scan.

### Batch preparation

Set the model options once, then use **Batch → Prepare STL files** or
**Prepare folder** and choose the output folder. Each input is processed
independently using those options. **Batch results** shows ready, flagged,
and failed jobs, and **Export ready** saves the ready models together. The
staging folder keeps the per-file report and flagged models for inspection.
Open a flagged result with **Review prepared model** to inspect the staged
STL beside the original scan. Approving that model queues it for group export.
Close or stop the batch to stop after the current STL finishes.

In Auto mode, a raised unmarked region along the detected arch triggers a
recognition retry. With GPU recognition selected, the app first tries a
higher-detail scan proxy and can retry with a rotated scan on the GPU.
A gap the retries cannot confirm is protected in the proposed cut and
flagged for review.

The managed recognition runtime is shared across installed versions. Existing source installations
can keep their `.runtime-cache/DentalModelSeg` environment. Set `DENTALMODELSEG_HOME` to select another
runtime-cache directory. GPU mode uses the local Pascal build when present, otherwise the installed Windows wheel.
Horseshoe uses the plane-cut workflow.

Pass a saved DentalModelSeg prediction VTK with the `DentalModelSegLabel` point
array to `experiments.dentalmodelseg_surface_margin`. The prediction and scan
must use the same oriented coordinates. The command uses the saved prediction
without rerunning tooth recognition. To compare multiple distances while
preparing the scan and projecting labels only once, add a repeatable
`--variant MARGIN_MM PREVIEW_PNG CUT_STL` option:

```text
python -m experiments.dentalmodelseg_surface_margin scan.stl prediction.vtk reference.ply --margin-mm 5 --output cut_5.png --cut-output cut_5.stl --variant 4.5 cut_45.png cut_45.stl --variant 6 cut_6.png cut_6.stl
```

## Current limitations

- STL units are assumed to be millimetres (STL does not store units).
- Automatic orientation expects one dominant open scan boundary.
- Scans with multiple holes must be repaired or pre-trimmed before processing.
- Very uneven scan skirts may use the safe original-boundary fallback rather
  than the requested horizontal crop.
- The base triangulation assumes a non-self-intersecting projected boundary.
- This is an engineering prototype, not validated medical-device software.

The next development gate should be a regression corpus of de-identified real
upper/lower scans with expected orientation, acceptable trim, single-component,
watertightness, and slicer-import results recorded for every case.

### Color Model

The viewport toggle displays recognized crowns in an approximate A2 shade and
gingiva in pink. STL export keeps the original geometry. On a scan without
saved recognition the first click starts tooth recognition in the background.
The bundled material samples are cropped, normalized and tinted from the
[MakeHuman teeth atlas](https://github.com/dmaugis/makehuman-py3-assets/blob/master/base/teeth/materials/teeth.png),
part of the [CC0 MakeHuman system assets](https://www.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html).

