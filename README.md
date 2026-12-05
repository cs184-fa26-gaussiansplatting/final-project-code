# Run Instructions

## What to bring in
* 3D model with geometry + material info
  * .obj + .mtl + texture files
  * .glb
  * .dae + textures
* Python 3 with numpy
* Blender 4.x for rendering

## Run the code
* Sample mesh to point cloud
  * `python code/src/sample.py data/test.obj -o output/points.npy --ply output/points.ply -n 10000 --seed 0`
  * OBJ `mtllib`/`map_Kd` textures are sampled through face UV coordinates; without UVs, material diffuse colors are used.
  * Training and conversion apply the same Y-up OBJ to Blender Z-up axis conversion as the Blender importer before mapping points into SuperSplat coordinates.
  * Training and evaluation composite splats over per-camera background plates rendered by Blender, preserving spatially varying HDRI backgrounds instead of approximating them with one color.
* View the sampled point cloud
  * `python code/src/view_points.py`
  * To view another file: `python code/src/view_points.py path/to/points.npy`
* Convert Blender Z-up points to SuperSplat axes (+X left, +Y away, +Z down; initial scale defaults to `0.001`, opacity to `1.0`)
  * `python code/src/convert.py output/points.npy -o output/splat.ply --opacity 1.0`
* Render reference images with Blender
  * `blender --background --python code/blender/setup_scene.py -- --mesh data/test.obj --hdri data/hdri.exr --outdir output/renders --cameras output/cameras.json --num-cams 8`
  * Relative input and output paths are resolved from the repository root, regardless of Blender's working directory.
  * Camera metadata stores Blender's exact world-to-camera matrices, intrinsics, and paths to background-only plates under `output/renders/backgrounds/`. Regenerate both the cameras file and renders after changing the mesh, HDRI, or camera setup; older metadata lacks these plates and falls back to a constant border color. Legacy pose-only metadata is rejected because it cannot describe Blender's camera roll reliably at the orbit poles.
  * Each camera render includes an additional background-only render, so generation takes longer than one render per camera.
  * The orbit radius scales with the mesh by default; pass `--radius` to set a fixed radius.
  * `--num-cams` sets the number of cameras in each orbit ring; the default produces 16 renders total.
* Train the Gaussian splat (requires an NVIDIA CUDA GPU; initialization uses the same coordinate mapping and default scale as `convert.py`)
  * `python code/src/train.py --points output/monkey.npy --cameras output/cameras.json --renders output/renders -o output/trained.ply`
  * The committed `output/cameras.json` and `output/renders/` correspond to `data/monkey/monkey.obj`, so the initial cloud must be `output/monkey.npy`.
  * Training progressively increases SH degree (every 1000 steps, up to degree 3), densifies/prunes Gaussians, and saves resumable checkpoints to `output/training.ckpt` every 500 steps. Longer runs are needed to reach degree 3 and the default 3000-step opacity reset. Resume with `--resume output/training.ckpt`.
  * Every evaluation saves side-by-side reference/render images under `output/train_eval/step_XXXXXX/`; the final images are saved under `output/train_eval/final/`.
  * Optional flags include `--auto-init-scale`, `--max-sh-degree`, `--sh-degree-interval`, `--refine-start-iter`, `--refine-every`, `--checkpoint-every`, `--checkpoint-path`, `--iterations`, per-parameter learning rates, and `--quiet`.
  * `gsplat`'s noisy first-use build output goes to `output/gsplat_build.log` (set `GSPLAT_VERBOSE=1` to disable redirection).
* Evaluate the trained splat
  * `python code/src/evaluate.py --ply output/trained.ply --cameras output/cameras.json --renders output/renders`
  * Writes side-by-side reference/render images to `output/eval/` and prints PSNR/SSIM.

## Training on Google Colab

Training uses `gsplat`'s differentiable rasterizer, which requires an NVIDIA CUDA GPU (there is no CPU fallback). A free Colab T4 is enough for the current 10k-Gaussian / 8-view scene.

1. Open `notebooks/train_colab.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set **Runtime > Change runtime type > Hardware accelerator > GPU**.
3. The repository is private, so the notebook needs a token to clone it:
   * Create a GitHub personal access token that can read this repo (fine-grained with **Contents: Read-only**, or classic with the `repo` scope).
   * In Colab open the **key icon** (Secrets), add `GITHUB_TOKEN`, and enable **Notebook access**.
   * Alternatively, download the repo as a ZIP and unzip it in `/content` instead of cloning.
4. Run the cells in order. The notebook will:
   * clone this repository using `GITHUB_TOKEN` (pre-generated monkey inputs are included)
   * install `gsplat` and `tqdm` (Colab already provides a CUDA-enabled PyTorch)
   * verify CUDA and `gsplat` are available
   * run the training stage:
     * `python code/src/train.py --points output/monkey.npy --cameras output/cameras.json --renders output/renders -o output/trained.ply`
   * download the trained `output/trained.ply`
5. Open the resulting `.ply` in [SuperSplat](https://superspl.at/).

Notes:
* The first `gsplat` rasterization call JIT-compiles CUDA kernels and can take a few minutes.
* The committed camera/render assets predate per-pixel background plates and trigger a warning plus a constant-color fallback. For a spatially varying HDRI such as `street_night.exr`, regenerate cameras and renders with the Blender command above, then make the generated camera JSON and `renders/` directory (including `renders/backgrounds/`) available at the paths configured in the notebook.
* `gsplat`'s build spinner/compiler output is redirected to `output/gsplat_build.log` so it cannot flood the notebook and crash the browser tab. Set `GSPLAT_VERBOSE=1` to see it live, or `tail output/gsplat_build.log` if initialization fails.
* Pass `--quiet` to `train.py` to print only periodic evaluations and the final result.
* Colab runtimes are ephemeral; download `trained.ply` or copy it to Google Drive before the session ends.
* Blender is not needed for training; it is only used to generate the reference renders.

## Outputs
* `output/points.npy`, `output/points.ply`
* `output/splat.ply`
* `output/renders/*.png`, `output/cameras.json`
* `output/renders/backgrounds/*.png`
* `output/trained.ply` (after training)
* `output/eval/compare_*.png` (after evaluation)
* `output/train_eval/step_XXXXXX/compare_*.png` (during training)
