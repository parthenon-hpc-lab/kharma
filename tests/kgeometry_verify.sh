#!/bin/bash
#
# KGeometry parity checks: run short problems with kgeometry/verify=true and report
# the verify lines from each log.  Every block should report 0 mismatches, for the
# direct field check ("KGeometry verify:"), the type check ("KGeometry verify types:")
# and the GRCoordinates-style adapter ("KGeometry verify adapter:").
#
# Usage (from anywhere):   tests/kgeometry_verify.sh
# Outputs and logs go to:  tests/kgeometry_verify/<case>/
#
# Expected:
#   bondi1d, sane2d    cached geometry, both checks on every block, run completes
#   sane2d_excise      also checks the polar half-cells.  Then crashes at the first
#                      step: polar excision writes X3 fluxes, which exist only in 3D.
#                      Expected, and unrelated to KGeometry.
#   mhdmodes           Cartesian Minkowski: no fields, only the type check
#   sane3d             small 3D torus: the type check reads every k (fields have none)
#   sane3d_excise      3D torus with transmitting polar boundaries and polar excision:
#                      checks the half-cells in a run that completes (one block in X3)
#   emhd_bondi         2D viscous Bondi (EMHD), 16x16 in four 8x8 blocks
#   rad_bondi          1D radiative Bondi (RadM1), 48 zones in four blocks
#
# Written for /bin/bash 3.2 (macOS): no associative arrays, no `timeout`.

set -u

TESTS_DIR=$(cd "$(dirname "$0")" && pwd)
KHARMA_DIR=$(dirname "$TESTS_DIR")
PARS="$KHARMA_DIR/pars"
OUT="$TESTS_DIR/kgeometry_verify"

# One thread: avoids the libgomp barrier hang seen on macOS
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

COMMON_GR="kgeometry/verify=true coordinates/connection_average_points=3 \
coordinates/correct_connections=true parthenon/meshblock/nx1=32 parthenon/time/nlim=10"

# Small 3D torus: 32x32x16 in 8 blocks of 16x16x8, so k > 0 is exercised.
# Doesn't use COMMON_GR, whose meshblock/nx1=32 would fill the whole mesh in x1.
# r_in is set explicitly: otherwise KHARMA insists on 5 zones inside the horizon,
# which 32 radial zones can't give.  r_in=1 is still inside it (r_hor ~ 1.35), and
# KHARMA only warns.  r_out=50 still contains the torus.
COMMON_3D="kgeometry/verify=true coordinates/connection_average_points=3 \
coordinates/correct_connections=true coordinates/r_in=1.0 coordinates/r_out=50 \
parthenon/mesh/nx1=32 parthenon/mesh/nx2=32 parthenon/mesh/nx3=16 \
parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=8 \
parthenon/time/nlim=5"

# 3D polar excision: transmitting X2 boundaries need all of X3 in one block
POLAR_3D="kgeometry/verify=true coordinates/connection_average_points=3 \
coordinates/correct_connections=true coordinates/r_in=1.0 coordinates/r_out=50 \
parthenon/mesh/nx1=32 parthenon/mesh/nx2=32 parthenon/mesh/nx3=16 \
parthenon/meshblock/nx1=16 parthenon/meshblock/nx2=16 parthenon/meshblock/nx3=16 \
parthenon/time/nlim=5"

# name | par file | extra arguments
CASES=(
  "bondi1d|bondi/bondi_1d.par|$COMMON_GR"
  "sane2d|tori_2d/sane2d.par|$COMMON_GR"
  "sane2d_excise|tori_2d/sane2d.par|$COMMON_GR boundaries/excise_polar_flux=true"
  "mhdmodes|tests/mhdmodes.par|kgeometry/verify=true parthenon/time/nlim=10"
  "sane3d|tori_3d/sane.par|$COMMON_3D"
  "sane3d_excise|tori_3d/sane.par|$POLAR_3D boundaries/inner_x2=transmitting \
boundaries/outer_x2=transmitting boundaries/excise_polar_flux=true"
  "emhd_bondi|emhd/bondi_viscous.par|kgeometry/verify=true parthenon/mesh/nx1=16 \
parthenon/mesh/nx2=16 parthenon/mesh/nx3=1 parthenon/meshblock/nx1=8 \
parthenon/meshblock/nx2=8 parthenon/meshblock/nx3=1 b_field/implicit=false \
parthenon/time/nlim=10"
  "rad_bondi|radM1/bondi_rad/bondi_rad1.par|kgeometry/verify=true \
parthenon/mesh/nx1=48 parthenon/meshblock/nx1=12 parthenon/time/nlim=10"
)

SUMMARY=""

for c in "${CASES[@]}"; do
  name=${c%%|*}
  rest=${c#*|}
  par=${rest%%|*}
  args=${rest#*|}

  dir="$OUT/$name"
  log="$dir/log_$name.txt"
  mkdir -p "$dir"

  echo
  echo "=================================================================="
  echo " $name   ($par)"
  echo "=================================================================="

  cd "$dir"
  # $args is unquoted on purpose: it holds several key=value arguments
  "$KHARMA_DIR/run.sh" -d . -i "$PARS/$par" $args > "$log" 2>&1
  status=$?
  cd - > /dev/null

  # The verify lines themselves
  grep "KGeometry verify" "$log"

  # Count only per-block result lines (Minkowski also prints a "no fields" notice)
  nverify=$(grep "KGeometry verify" "$log" | grep -c "mismatches")
  nbad=$(grep "KGeometry verify" "$log" | grep "mismatches" | grep -v -c ": 0 mismatches")
  ncycle=$(grep -E "^cycle=" "$log" | tail -1 | sed -E 's/.*cycle=([0-9]+).*/\1/')
  crashed=$(grep -E -c "Segmentation fault|Process received signal|terminate called|Abort" "$log")

  echo "------------------------------------------------------------------"
  echo " exit status:      $status"
  echo " verify lines:     $nverify   (nonzero mismatches: $nbad)"
  echo " last cycle:       ${ncycle:-none}"
  if grep -q "walltime used" "$log"; then
    echo " completed:        yes"
  else
    echo " completed:        NO"
  fi
  if [ "$crashed" -gt 0 ]; then
    echo " crash lines:"
    grep -E "Segmentation fault|Process received signal|terminate called|Abort|what\(\)" "$log" | head -5
  fi
  echo " log:              $log"

  # PASS needs verify lines, all with 0 mismatches.  Only sane2d_excise may crash.
  if [ "$nverify" -gt 0 ] && [ "$nbad" -eq 0 ]; then
    if [ "$status" -eq 0 ] && grep -q "walltime used" "$log"; then
      verdict="PASS"
    elif [ "$name" = "sane2d_excise" ]; then
      verdict="PASS (verify ok; expected 2D excision crash)"
    else
      verdict="FAIL (verify ok, but run did not complete)"
    fi
  else
    verdict="FAIL"
  fi
  SUMMARY="$SUMMARY
 $(printf '%-15s' "$name") $verdict"
done

echo
echo "=================================================================="
echo " Summary"
echo "=================================================================="
echo "$SUMMARY"
echo
