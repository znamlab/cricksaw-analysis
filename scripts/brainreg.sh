#!/bin/bash

#SBATCH -p ncpu # partition (queue)
#SBATCH -N 1   # number of nodes
#SBATCH -c 8   # number of CPU cores
#SBATCH --mem 64G # memory pool for all cores
#SBATCH -t 1-0:0 # time (D-HH:MM)
#SBATCH -o brainreg_%j.out

root_path="/nemo/lab/znamenskiyp/home/shared/projects"

# Validate required variables
if [ -z "$PROJECT" ] || [ -z "$MOUSE" ]; then
    echo "Error: Both PROJECT and MOUSE must be specified!" >&2
    echo "Usage: PROJECT=<project> MOUSE=<mouse> [ORIENTATION=psl|asr|ail] [SUBFOLDER=<subfolder>] [RESOLUTION=10|25] sbatch scripts/brainreg.sh" >&2
    exit 1
fi

project="$PROJECT"
mouse="$MOUSE"
subfolder="${SUBFOLDER:-}"
orientation="${ORIENTATION:-psl}"

# 1. Resolve base directory (respect explicit subfolder, or auto-detect downsampled_stacks location)
if [ -n "$subfolder" ]; then
    base_dir="$root_path/$project/$mouse/$subfolder"
else
    ds_dir=$(find "$root_path/$project/$mouse" -maxdepth 3 -type d -name "downsampled_stacks" 2>/dev/null | head -n 1)
    if [ -n "$ds_dir" ]; then
        base_dir="${ds_dir%/downsampled_stacks}"
    else
        base_dir="$root_path/$project/$mouse"
    fi
fi

# 2. Determine resolution: use $RESOLUTION if specified, otherwise auto-detect (010_micron -> 025_micron)
if [ -n "$RESOLUTION" ]; then
    resolution="$RESOLUTION"
elif [ -d "$base_dir/downsampled_stacks/010_micron" ]; then
    resolution="10"
elif [ -d "$base_dir/downsampled_stacks/025_micron" ]; then
    resolution="25"
else
    resolution="10"
fi

res_padded=$(printf "%03d_micron" "$resolution")
stack_dir="$base_dir/downsampled_stacks/$res_padded"

if [ ! -d "$stack_dir" ]; then
    echo "Error: Stack directory '$stack_dir' not found!" >&2
    exit 1
fi

# 3. Detect channels
cell_file=$(ls "$stack_dir"/ds_*_ch02*.tif 2>/dev/null | head -n 1)
additional_file=$(ls "$stack_dir"/ds_*_ch03*.tif 2>/dev/null | head -n 1)

# If only one channel is present (e.g. only ch03 was acquired)
if [ -z "$cell_file" ] && [ -n "$additional_file" ]; then
    cell_file="$additional_file"
    additional_file=""
fi

if [ -z "$cell_file" ]; then
    echo "Error: No image stack found in '$stack_dir'!" >&2
    exit 1
fi

# 4. Optional additional channel argument
additional_args=()
if [ -n "$additional_file" ] && [ -f "$additional_file" ]; then
    additional_args=(-a "$additional_file")
fi

atlas="allen_mouse_${resolution}um"
output_dir="$base_dir/brainreg_results"

echo "Loading conda environment"
source ~/.bashrc
conda activate brainglobe
echo "Export library path"
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.conda/envs/brainglobe/lib/

echo "Running brainreg with parameters:"
echo "  project:         $project"
echo "  mouse:           $mouse"
echo "  orientation:     $orientation"
echo "  base_dir:        $base_dir"
echo "  cell_file:       $cell_file"
echo "  additional_file: ${additional_file:-None}"
echo "  output_dir:      $output_dir"
echo "  atlas:           $atlas"
echo "  voxel_size:      $resolution $resolution $resolution"
echo ""

brainreg "$cell_file" "$output_dir" "${additional_args[@]}" \
    -v "$resolution" "$resolution" "$resolution" \
    --orientation "$orientation" \
    --atlas "$atlas" \
    --n-free-cpus 1
