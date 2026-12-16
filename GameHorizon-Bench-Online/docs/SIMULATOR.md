# Linux simulator setup

Use a dedicated Python 3.10 environment with Java 8 and MineStudio 1.1.6. The bench uses a remote vision model API. This example uses the CPU build of PyTorch for local simulation.

```sh
conda create -n gamehorizon-online -c conda-forge python=3.10 openjdk=8 pip
conda activate gamehorizon-online
export JAVA_HOME="$CONDA_PREFIX"

python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[simulator]' 'opencv-python==4.8.0.74' \
  'opencv-python-headless==4.8.0.74' 'pyglet==1.4.0b1'
```

The explicit OpenCV pins select MineStudio's required yanked release. The pyglet prerelease is the version used for the Linux runtime.

On Ubuntu or Debian, install Xvfb and the display libraries.

```sh
sudo apt-get update
sudo apt-get install -y xvfb xauth mesa-utils libgl1-mesa-dri libglx-mesa0 \
  libegl1 libegl-mesa0 libgl1 libglu1-mesa libosmesa6 libx11-6 libxext6 \
  libxrender1 libxtst6 libxi6 libxrandr2 libxcursor1 libxinerama1 libxxf86vm1
```

From the bench directory, prepare the engine and configure the launcher to use its assigned display.

```sh
export MINESTUDIO_DIR="$PWD/.minestudio"
export MALMO_MINECRAFT_OUTPUT_LOGDIR="$PWD/logs/malmo"
export LIBGL_ALWAYS_SOFTWARE=1
mkdir -p "$MINESTUDIO_DIR" "$MALMO_MINECRAFT_OUTPUT_LOGDIR"
python scripts/prepare_simulator.py
java -version

xvfb-run -a -s '-screen 0 1280x720x24 +extension GLX' \
  gamehorizon-online validate --task ins_plan_test_0029 --simulator
```

Run parallel jobs directly so the coordinator can start one Xvfb display per worker. It shares the engine files and gives each worker its own Malmo base port and scratch directory under the system temporary directory. If you set `TMPDIR`, use a node-local filesystem for the worker databases. Use distinct output directories and nonoverlapping port ranges for simultaneous coordinators. By default, display selection starts at 100 and base ports start at 19000 with a stride of 4000. Use `--workers`, `--display-start` and `--port-start` to change those settings on a new run or resume.
