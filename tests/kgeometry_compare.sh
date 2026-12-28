#!/bin/bash
#
# KGeometry bit-for-bit regression: moving kernels onto the geometry fields must not
# change a single output bit.  Run once with "baseline" on the build before a change,
# then with "compare" on the build after it.  compare fails if any dataset in any
# final dump differs at all.
#
# Usage (from anywhere):
#   tests/kgeometry_compare.sh baseline [--force]   record .../baseline/
#   tests/kgeometry_compare.sh compare              run into .../compare/, diff vs baseline
#
# baseline refuses to overwrite an existing baseline unless given --force: the
# baseline must come from the build *before* the change being tested.
#
# Environment (optional):
#   KG_COMPARE_ROOT   where runs go (default: tests/kgeometry_compare next to this script)
#   KG_BASELINE       baseline to compare against (default: $KG_COMPARE_ROOT/baseline)
#   KG_CASES          space-separated case names to run (default: all)
# The binary used is always the one next to this script (../kharma.host, via run.sh).
#
# Dumps are forced to double precision: single-precision output would hide any
# difference smaller than ~1e-7 relative.  History files (the reductions) are written
# with %.17e and compared byte for byte.
#
# Cases: the kgeometry_verify.sh problems that run to completion, plus an EMHD and a
# radiation problem, so the EMHD and radiation branches of the flux path are covered.
#
# Written for /bin/bash 3.2 (macOS): no associative arrays, no `timeout`.

set -u

MODE=${1:-}
FORCE=${2:-}
if [ "$MODE" != "baseline" ] && [ "$MODE" != "compare" ]; then
  echo "Usage: $0 baseline [--force] | compare"
  exit 2
fi

TESTS_DIR=$(cd "$(dirname "$0")" && pwd)
KHARMA_DIR=$(dirname "$TESTS_DIR")
PARS="$KHARMA_DIR/pars"
ROOT=${KG_COMPARE_ROOT:-"$TESTS_DIR/kgeometry_compare"}
BASELINE=${KG_BASELINE:-"$ROOT/baseline"}
OUT="$ROOT/$MODE"

if [ "$MODE" = "baseline" ] && [ -d "$OUT" ] && [ "$FORCE" != "--force" ]; then
  echo "A baseline already exists in $OUT"
  echo "It should come from the build before the change you are testing."
  echo "To replace it anyway: $0 baseline --force"
  exit 2
fi
if [ "$MODE" = "compare" ] && [ ! -d "$BASELINE" ]; then
  echo "No baseline in $BASELINE: run '$0 baseline' on the earlier build first"
  exit 2
fi

# One thread: avoids the libgomp barrier hang seen on macOS, and keeps runs reproducible
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

# Every case writes its dumps in double precision
DOUBLE="parthenon/output0/single_precision_output=false"

COMMON_GR="coordinates/connection_average_points=3 coordinates/correct_connections=true \
parthenon/meshblock/nx1=32 parthenon/time/nlim=10 $DOUBLE"

COMMON_3D="coordinates/connection_average_points=3 coordinates/correct_connections=true \
coordinates/r_in=1.0 coordinates/r_out=50 \
parthenon/mesh/nx1=32 parthenon/mesh/nx2=32 parthenon/mesh/nx3=16 \
parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=8 \
parthenon/time/nlim=5 $DOUBLE"

# 3D polar boundary cases: transmitting X2 boundaries need all of X3 in one block
POLAR_3D="coordinates/connection_average_points=3 coordinates/correct_connections=true \
coordinates/r_in=1.0 coordinates/r_out=50 \
parthenon/mesh/nx1=32 parthenon/mesh/nx2=32 parthenon/mesh/nx3=16 \
parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=16 \
parthenon/time/nlim=5 $DOUBLE"

# The floor_* cases run sane2d with each floor injection frame the default doesn't use.
# Some frames fail inversion in many cells; don't let KHARMA quit over it.
NOKILL="inverter/kill_on_pflags_pct=0"

# name | par file | extra arguments
CASES=(
  "bondi1d|bondi/bondi_1d.par|$COMMON_GR"
  "sane2d|tori_2d/sane2d.par|$COMMON_GR"
  "mhdmodes|tests/mhdmodes.par|parthenon/time/nlim=10 $DOUBLE"
  "sane3d|tori_3d/sane.par|$COMMON_3D"
  "emhd_bondi|emhd/bondi_viscous.par|parthenon/mesh/nx1=16 parthenon/mesh/nx2=16 \
parthenon/mesh/nx3=1 parthenon/meshblock/nx1=8 parthenon/meshblock/nx2=8 \
parthenon/meshblock/nx3=1 b_field/implicit=false parthenon/time/nlim=10 $DOUBLE"
  "rad_bondi|radM1/bondi_rad/bondi_rad1.par|parthenon/mesh/nx1=48 \
parthenon/meshblock/nx1=12 parthenon/time/nlim=10 $DOUBLE"
  "sane2d_fofc|tori_2d/sane2d.par|$COMMON_GR fofc/on=true fofc/pcp=true \
fofc/use_eh_buffer=true"
  "sane2d_onedw|tori_2d/sane2d.par|$COMMON_GR inverter/type=onedw \
inverter/kill_on_pflags_pct=0"
  "floor_kastaun|tori_2d/sane2d.par|$COMMON_GR floors/enough_e=false $NOKILL"
  "floor_fluid|tori_2d/sane2d.par|$COMMON_GR floors/frame=fluid $NOKILL"
  "floor_drift|tori_2d/sane2d.par|$COMMON_GR floors/frame=drift $NOKILL"
  "floor_mixed_fn|tori_2d/sane2d.par|$COMMON_GR floors/frame=mixed_fluid_normal \
floors/frame_switch_r=10 $NOKILL"
  "floor_mixed_nd|tori_2d/sane2d.par|$COMMON_GR floors/frame=mixed_normal_drift $NOKILL"
  "sane3d_excise|tori_3d/sane.par|$POLAR_3D boundaries/inner_x2=transmitting \
boundaries/outer_x2=transmitting boundaries/excise_polar_flux=true"
  "sane3d_cancel|tori_3d/sane.par|$POLAR_3D boundaries/cancel_U3_inner_x2=true \
boundaries/cancel_U3_outer_x2=true boundaries/cancel_T3_inner_x2=true \
boundaries/cancel_T3_outer_x2=true"
  "sane2d_wind|tori_2d/sane2d.par|$COMMON_GR wind/on=true parthenon/time/start_dt_light=true"
  "sane2d_fluxct|tori_2d/sane2d.par|$COMMON_GR b_field/solver=flux_ct"
  "emhd_limits|emhd/bondi_viscous.par|parthenon/mesh/nx1=16 parthenon/mesh/nx2=16 \
parthenon/mesh/nx3=1 parthenon/meshblock/nx1=8 parthenon/meshblock/nx2=8 \
parthenon/meshblock/nx3=1 b_field/implicit=false parthenon/time/nlim=10 \
emhd/stability_limits=true $DOUBLE"
  "rad_floors|radM1/bondi_rad/bondi_rad1.par|parthenon/mesh/nx1=48 \
parthenon/meshblock/nx1=12 parthenon/time/nlim=10 floors/disable_floors=false \
radM1/u_rad_floor=1e-12 $DOUBLE"
  "rad_torus2d|radM1/rad_fmtorus_2d.par|parthenon/mesh/nx1=128 parthenon/mesh/nx2=64 \
parthenon/meshblock/nx1=64 parthenon/meshblock/nx2=32 parthenon/time/nlim=10 \
opac/tops_table_file=$KHARMA_DIR/opac_table/solar_opac.sp5 $DOUBLE"
  "sane2d_electrons|tori_2d/sane2d_electrons.par|$COMMON_GR"
  "sane2d_cleanup|tori_2d/sane2d.par|$COMMON_GR b_cleanup/on=true \
parthenon/mesh/multigrid=true b_cleanup/no_clean_below=0 \
b_cleanup/use_normalized_divb=true"
  "chakrabarti2d|tori_2d/chakrabarti2d.par|$COMMON_GR"
  "sane2d_blob|tori_2d/sane2d.par|$COMMON_GR blob/add_blob=true blob/th=1.5707963 blob/phi=3.14159265"
  "radmhdmodes|radM1/radmhdmodes/radmhdmodes.par|parthenon/meshblock/nx1=16 \
parthenon/time/nlim=10 $DOUBLE"
  "sane2d_smr|smr/sane2d_refined.par|coordinates/connection_average_points=3 \
coordinates/correct_connections=true parthenon/mesh/nx1=128 parthenon/mesh/nx2=128 \
parthenon/meshblock/nx1=32 parthenon/meshblock/nx2=32 parthenon/time/nlim=10 $DOUBLE"
  "mhdmodes_smr|smr/mhdmodes_refined.par|parthenon/time/nlim=10 $DOUBLE"
)

SUMMARY=""
FAILED=0

for c in "${CASES[@]}"; do
  name=${c%%|*}
  rest=${c#*|}
  par=${rest%%|*}
  args=${rest#*|}

  if [ -n "${KG_CASES:-}" ]; then
    case " $KG_CASES " in
      *" $name "*) ;;
      *) continue ;;
    esac
  fi

  dir="$OUT/$name"
  log="$dir/log_$name.txt"
  rm -rf "$dir"
  mkdir -p "$dir"

  echo "=== $MODE: $name   ($par)"
  cd "$dir"
  # History files at full precision, so the reductions are compared bit for bit too.
  # The history block's number differs between par files: look it up.
  hblk=$(awk '/^<parthenon\/output[0-9]+>/ {b=$0; gsub(/[<>]/, "", b)}
              /^ *file_type *= *hst/ {print b; exit}' "$PARS/$par")
  hist=""
  if [ -n "$hblk" ]; then hist="$hblk/data_format=%.17e"; fi
  # $args and $hist are unquoted on purpose: they hold key=value arguments
  "$KHARMA_DIR/run.sh" -d . -i "$PARS/$par" $args $hist > "$log" 2>&1
  status=$?
  cd - > /dev/null

  # Final dumps may land in a subdirectory, depending on the par file
  dumps=$(cd "$dir" && find . -name "*.final.phdf" | sort)
  if [ "$status" -ne 0 ] || [ -z "$dumps" ]; then
    SUMMARY="$SUMMARY
 $(printf '%-12s' "$name") RUN FAILED (exit $status; see $log)"
    FAILED=1
    continue
  fi

  if [ "$MODE" = "baseline" ]; then
    SUMMARY="$SUMMARY
 $(printf '%-12s' "$name") recorded: $(echo $dumps)"
    continue
  fi

  # compare: every dataset of every final dump must be identical
  verdict="IDENTICAL"
  base="$BASELINE/$name"
  for d in $dumps; do
    if [ ! -f "$base/$d" ]; then
      verdict="NO BASELINE for $d"
      FAILED=1
      continue
    fi
    for ds in $(h5ls "$base/$d" | awk '$2 == "Dataset" {print $1}'); do
      if ! h5diff -q "$base/$d" "$dir/$d" "/$ds" "/$ds" > /dev/null 2>&1; then
        verdict="DIFFERS"
        FAILED=1
        echo "   differs: $d /$ds"
      fi
    done
  done
  # History files (reductions): must match byte for byte
  for h in $(cd "$dir" && find . -name "*.hst" | sort); do
    if [ ! -f "$base/$h" ]; then
      verdict="NO BASELINE for $h"
      FAILED=1
    elif ! cmp -s "$base/$h" "$dir/$h"; then
      verdict="DIFFERS"
      FAILED=1
      echo "   differs: $h"
    fi
  done
  SUMMARY="$SUMMARY
 $(printf '%-12s' "$name") $verdict"
done

echo
echo "=================================================================="
echo " Summary ($MODE; baseline: $BASELINE)"
echo "=================================================================="
echo "$SUMMARY"
echo
exit $FAILED
