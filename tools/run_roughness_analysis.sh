#!/bin/bash
# run_roughness_analysis.sh -- the whole roughness sweep (params_roughness.toml)
#
# Reads sweep_output/roughness/ (labels are found at any depth) and runs:
#   1  roughness pairs   each z0's shoal run against its cape-only twin:
#                        cape_transport (offshore transport) and
#                        cape_dye_export (where shelf water goes)
#   2  resolution check  the z4 and z3 shoal runs at dz = 1 and 0.5 m, as
#                        single runs (the dz05 runs have no cape twins):
#                        does the z4 - z3 contrast survive dz = 0.5 m?
#   3  offshore drag     RG_z2 against RG_z2_ofs (drag on the shelf only):
#                        how much of z2's response is drag on the 50 m floor
#   4  offshore waves    the isotherm wiggles offshore (midy section): resolved
#                        internal waves or 2 dx noise? tools/offshore_waves.m
#   5  biharmonic test   RG_z4 against RG_z4_nu4 (horizontal nu4 = 4.5e4 m^4/s):
#                        is the offshore noise gone, and is the transport unchanged?
#                        Plus RG_z4_nu4weak (nu4 = 1e4): is a weaker nu4 enough?
# Averages over the last 25 days of 50 (the north gate flushes in ~22).
#
# Usage (from anywhere, on Derecho or Casper):
#   ./tools/run_roughness_analysis.sh
# Output: the printed tables, and plots/cape_transport_roughness*.png,
# plots/cape_dye_export_roughness*.png (_dz: the resolution check; _ofs: offshore drag),
# plots/offshore_waves_roughness.png (_nu4: the biharmonic test). Save the tables with
#   ./tools/run_roughness_analysis.sh 2>&1 | tee out/roughness_analysis.log

set -u
cd "$(dirname "$0")"

PAIRS="RG_free_shoal:RG_free_cape RG_z4_shoal:RG_z4_cape RG_z3_shoal:RG_z3_cape RG_z2_shoal:RG_z2_cape"
RES="RG_z4_shoal RG_z4_shoal_dz05 RG_z3_shoal RG_z3_shoal_dz05"

echo "############ 1  ROUGHNESS PAIRS: transport ############"
OPTS="'last', 25, 'name', 'roughness'" ./run_cape_transport.sh $PAIRS
echo "############ 1  ROUGHNESS PAIRS: dye export ############"
OPTS="'last', 25, 'name', 'roughness'" ./run_cape_dye_export.sh $PAIRS
echo "############ 2  RESOLUTION (dz = 1 vs 0.5 m): transport ############"
OPTS="'last', 25, 'name', 'roughness_dz'" ./run_cape_transport.sh $RES
echo "############ 2  RESOLUTION (dz = 1 vs 0.5 m): dye export ############"
OPTS="'last', 25, 'name', 'roughness_dz'" ./run_cape_dye_export.sh $RES
OFS="RG_z2_shoal:RG_z2_cape RG_z2_ofs_shoal:RG_z2_ofs_cape"
echo "############ 3  OFFSHORE DRAG (z2 vs z2, shelf-only drag): transport ############"
OPTS="'last', 25, 'name', 'roughness_ofs'" ./run_cape_transport.sh $OFS
echo "############ 3  OFFSHORE DRAG (z2 vs z2, shelf-only drag): dye export ############"
OPTS="'last', 25, 'name', 'roughness_ofs'" ./run_cape_dye_export.sh $OFS
echo "############ 4  OFFSHORE WAVES: waves or grid noise? ############"
OPTS="'last', 25, 'name', 'roughness'" ./run_offshore_waves.sh RG_free_shoal RG_z4_shoal RG_z3_shoal RG_z2_shoal RG_z2_ofs_shoal RG_z4_shoal_dz05
NU4="RG_z4_shoal:RG_z4_cape RG_z4_nu4_shoal:RG_z4_nu4_cape"
echo "############ 5  BIHARMONIC TEST (z4 vs z4 + nu4): transport ############"
OPTS="'last', 25, 'name', 'roughness_nu4'" ./run_cape_transport.sh $NU4
echo "############ 5  BIHARMONIC TEST (z4 vs z4 + nu4): dye export ############"
OPTS="'last', 25, 'name', 'roughness_nu4'" ./run_cape_dye_export.sh $NU4
echo "############ 5  BIHARMONIC TEST: offshore noise ############"
OPTS="'last', 25, 'name', 'roughness_nu4'" ./run_offshore_waves.sh RG_z4_shoal RG_z4_nu4weak_shoal RG_z4_nu4_shoal
echo "############ 5  BIHARMONIC TEST: shoal runs at nu4 = 0, 1e4, 4.5e4 ############"
OPTS="'last', 25, 'name', 'roughness_nu4_single'" ./run_cape_transport.sh RG_z4_shoal RG_z4_nu4weak_shoal RG_z4_nu4_shoal
