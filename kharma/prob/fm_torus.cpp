/*
 *  File: fm_torus.cpp
 *
 *  BSD 3-Clause License
 *
 *  Copyright (c) 2020, AFD Group at UIUC
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice, this
 *     list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the copyright holder nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 *  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 *  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 *  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 *  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 *  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "fm_torus.hpp"

#include "coordinate_utils.hpp"
#include "floors.hpp"
#include "types.hpp"

#include "radM1.hpp"
#include "geometry/pack_geom.hpp"

using namespace FMTorus;

template<typename Geom>
TaskStatus InitializeFMTorusGeom(
    std::shared_ptr<MeshBlockData<Real>>& rc, ParameterInput* pin)
{
    auto pmb = rc->GetBlockPointer();
    GridScalar rho = rc->Get("prims.rho").data;
    GridScalar u = rc->Get("prims.u").data;
    GridVector uvec = rc->Get("prims.uvec").data;

    const GReal rin = pin->GetOrAddReal("torus", "rin", 6.0);
    const GReal rmax = pin->GetOrAddReal("torus", "rmax", 12.0);
    const Real kappa = pin->GetOrAddReal("torus", "kappa", 1.e-3);
    const GReal tilt_deg = pin->GetOrAddReal("torus", "tilt", 0.0);
    const GReal tilt = tilt_deg / 180. * M_PI;

    const Real gam = pmb->packages.Get("eos")->Param<Real>("gm1") + 1.0;

    IndexDomain domain = IndexDomain::interior;
    const int is = pmb->cellbounds.is(domain), ie = pmb->cellbounds.ie(domain);
    const int js = pmb->cellbounds.js(domain), je = pmb->cellbounds.je(domain);
    const int ks = pmb->cellbounds.ks(domain), ke = pmb->cellbounds.ke(domain);

    // Get coordinate systems
    // G clearly holds a reference to an existing system G.coords.base,
    // but we don't know if it's KS or BL coordinates
    // Since we can't create a system and assign later, we just
    // rebuild copies of both based on the BH spin "a"
    const GReal a = pmb->coords.coords.get_a();
    const auto gpack = KGeometry::GetGeomPack<Geom>(rc.get());

    // Fishbone-Moncrief parameters
    Real l = lfish_calc(a, rmax);

    // RadM1 initialization alongside torus.
    //  I think this can be moved to RadM1::Initialize, but for now it's easier to just
    //  have it here since we need the plasma four-velocity. especially since we want to
    //  test the radiation with other problems, and we should be able to initialize it
    //  without the torus solution.
    const bool use_rad = pmb->packages.AllPackages().count("RadM1");

    GridScalar uu_rad;
    GridVector uvec_rad;
    if (use_rad) {
        uu_rad = rc->Get("prims.u_rad").data;
        uvec_rad = rc->Get("prims.uvec_rad").data;
    }

    pmb->par_for("fm_torus_init", ks, ke, js, je, is, ie,
        KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
        {
            const auto G = KGeometry::MakePackGeom<Geom>(gpack,0);
            GReal Xnative[GR_DIM], Xembed[GR_DIM], Xmidplane[GR_DIM];
            G.coord(k, j, i, Loci::center, Xnative);
            G.coord_embed(k, j, i, Loci::center, Xembed);
            // What are our corresponding "midplane" values for evaluating the function?
            rotate_polar(Xembed, tilt, Xmidplane);

            GReal r = Xmidplane[1], th = Xmidplane[2];
            GReal sth = sin(th);
            GReal cth = cos(th);

            Real lnh = lnh_calc(a, l, rin, r, th);

            // Region inside magnetized torus; u^i is calculated in
            // Boyer-Lindquist coordinates, as per Fishbone & Moncrief,
            // so it needs to be transformed at the end
            // everything outside is left 0 to be added by the floors
            if (lnh >= 0. && r >= rin) {
                Real r2 = r * r;
                Real a2 = a * a;
                Real DD = r2 - 2. * r + a2;
                Real AA = m::pow(r2 + a2, 2) - DD * a2 * sth * sth;
                Real SS = r2 + a2 * cth * cth;

                // Calculate rho and u
                Real hm1 = m::exp(lnh) - 1.;
                Real rho_l = m::pow(hm1 * (gam - 1.) / (kappa * gam), 1. / (gam - 1.));
                Real u_l = kappa * m::pow(rho_l, gam) / (gam - 1.);

                // Calculate u^phi
                Real expm2chi = SS * SS * DD / (AA * AA * sth * sth);
                Real up1 = m::sqrt((-1. + m::sqrt(1. + 4. * l * l * expm2chi)) / 2.);
                Real up = 2. * a * r * m::sqrt(1. + up1 * up1) / m::sqrt(AA * SS * DD) +
                          m::sqrt(SS / AA) * up1 / sth;

                const Real ucon_tilt[GR_DIM] = {0., 0., 0., up};
                Real ucon_bl[GR_DIM];
                rotate_polar_vec(Xmidplane, ucon_tilt, -tilt, Xembed, ucon_bl);

                // Then set u^t and transform the 4-vector to KS if necessary,
                // and then to native coordinates
                Real ucon_native[GR_DIM];
                G.coords.bl_fourvel_to_native(Xnative, ucon_bl, ucon_native);

                // Convert native 4-vector to primitive u-twiddle, see Gammie '04
                Real gcon[GR_DIM][GR_DIM], u_prim[NVEC];
                G.gcon(Loci::center, j, i, gcon);
                fourvel_to_prim(gcon, ucon_native, u_prim);

                rho(k, j, i) = rho_l;
                u(k, j, i) = u_l;
                uvec(0, k, j, i) = u_prim[0];
                uvec(1, k, j, i) = u_prim[1];
                uvec(2, k, j, i) = u_prim[2];

                // Out of the package modification RADM1.
                if (use_rad) {
                    uu_rad(k, j, i) = 0.0;
                    // uvec_rad(0, k, j, i) = u_prim[0];
                    // uvec_rad(1, k, j, i) = u_prim[1];
                    // uvec_rad(2, k, j, i) = u_prim[2];
                    uvec_rad(0, k, j, i) = 0.0;
                    uvec_rad(1, k, j, i) = 0.0;
                    uvec_rad(2, k, j, i) = 0.0;
                }
            }
        });

    // Find rho_max "analytically" by looking over the whole mesh domain for the maximum
    // in the midplane Done device-side for speed (for large 2D meshes this may get bad)
    // but may work fine in HostSpace Note this covers the full domain on each rank: it
    // doesn't need a grid so it's not a memory problem, and an MPI synch as is done for
    // beta_min would be a headache
    GReal x1min = pmb->pmy_mesh->mesh_size.xmin(
        X1DIR); // TODO probably could get domain from GRCoords
    GReal x1max = pmb->pmy_mesh->mesh_size.xmax(X1DIR);
    // Add back 2D if torus solution may not be largest in midplane (before tilt ofc)
    // GReal x2min = pmb->pmy_mesh->mesh_size.x2min;
    // GReal x2max = pmb->pmy_mesh->mesh_size.x2max;
    GReal dx = 0.001;
    int nx1 = (x1max - x1min) / dx;
    // int nx2 = (x2max - x2min) / dx;

    // If we print diagnostics, do so only from block 0 as the others do exactly the same
    // thing Since this is initialization, we are guaranteed to have a block 0
    if (pmb->gid == 0 && pmb->packages.Get("Globals")->Param<int>("verbose") > 0) {
        std::cout << "Calculating maximum density:" << std::endl;
        std::cout << "a = " << a << std::endl;
        std::cout << "dx = " << dx << std::endl;
        std::cout << "x1min->x1max: " << x1min << " " << x1max << std::endl;
        std::cout << "nx1 = " << nx1 << std::endl;
        // cout << "x2min->x2max: " << x2min << " " << x2max << std::endl;
        // cout << "nx2 = " << nx2 << std::endl;
    }

    // TODO split this out
    Real rho_max = 0;
    Kokkos::Max<Real> max_reducer(rho_max);
    pmb->par_reduce(
        "fm_torus_maxrho", 0, nx1,
        KOKKOS_LAMBDA(const int& i, parthenon::Real& local_result)
        {
            const auto G = KGeometry::MakePackGeom<Geom>(gpack,0);
            GReal x1 = x1min + i * dx;
            // GReal x2 = x2min + j*dx;
            GReal Xnative[GR_DIM] = {0, x1, 0, 0};
            GReal Xembed[GR_DIM];
            G.coords.coord_to_embed(Xnative, Xembed);
            const GReal r = Xembed[1];
            // Regardless of native coordinate shenanigans,
            // set th=pi/2 since the midplane is densest in the solution
            const GReal rho = fm_torus_rho(a, rin, rmax, gam, kappa, r, M_PI_2);
            // TODO umax for printing/recording?

            // Record max
            if (rho > local_result) local_result = rho;
        },
        max_reducer);

    // Record and print normalization factor
    if (!(pmb->packages.Get("GRMHD")->AllParams().hasKey("rho_norm")))
        pmb->packages.Get("GRMHD")->AllParams().Add("rho_norm", rho_max);
    if (pmb->gid == 0 && pmb->packages.Get("Globals")->Param<int>("verbose") > 0) {
        std::cout << "Initial maximum density is " << rho_max << std::endl;
    }

    pmb->par_for("fm_torus_normalize", ks, ke, js, je, is, ie,
                 KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
        {
            rho(k, j, i) /= rho_max;
            u(k, j, i) /= rho_max;

            if (use_rad) {
                // start to 0.1% the value of u, just to help solver in the first initial
                // steps.
                RadM1::initialize_radiation_pressure(u(k, j, i), uu_rad(k, j, i));
            }
        });

    // Apply floors to initialize the rest of the domain (regardless whether we'll use
    // them later) Since the conserved vars U are not initialized, this is effectively
    // done in *fluid frame*, even if NOF frame is chosen (iharm3d does the same iiuc)
    // This is probably not a huge issue, just good to state explicitly
    Floors::ApplyInitialFloors(pin, rc.get(), IndexDomain::interior);

    if (use_rad) {
        const Real u_rad_floor = pmb->packages.Get("RadM1")->Param<Real>("u_rad_floor");
        pmb->par_for("fm_torus_rad_after_floors", ks, ke, js, je, is, ie,
                     KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
            {
                if (uu_rad(k, j, i) <= u_rad_floor) {
                    Real uu_rad_init;
                    RadM1::initialize_radiation_pressure(u(k, j, i), uu_rad_init);
                    uu_rad(k, j, i) = m::max(uu_rad_init, u_rad_floor);
                }
            });
        RadM1::ApplyRadM1Floors(rc.get(), IndexDomain::interior);
        RadM1::BlockPtoU(rc.get(), IndexDomain::interior, false);
    }

    return TaskStatus::complete;
}

TaskStatus InitializeFMTorus(
    std::shared_ptr<MeshBlockData<Real>>& rc, ParameterInput* pin)
{
    return KGeometry::Dispatch(rc->GetBlockPointer()->packages, [&](auto geom) {
        return InitializeFMTorusGeom<decltype(geom)>(rc, pin);
    });
}