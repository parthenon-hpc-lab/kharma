/*
 *  File: floors_functions.hpp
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
#pragma once

#include "floors.hpp"
// For template specializations since inverter needs floors too
#include "entropy.hpp"
#include "kastaun.hpp"
#include "onedw.hpp"

// phoebus includes
#include "microphysics/eos_kharma/eos_kharma.hpp"
#include "phoebus_utils/variables.hpp"

/**
 * Device-side functions for applying GRMHD floors
 */
namespace Floors
{

/**
 * Apply all ceilings together, currently at most one on velocity and two on internal
 * energy
 * TODO REALLY need to take fflag here and only compute existing values if we know the
 * floor was hit
 *
 * LOCKSTEP: this function respects P and returns consistent P<->U
 */
template<typename GeomT>
KOKKOS_INLINE_FUNCTION void apply_ceilings(const GeomT& G,
    const VariablePack<Real>& P, const VarMap& m_p, const int& k, const int& j,
    const int& i, const Floors::Prescription& floors, const VariablePack<Real>& U,
    const VarMap& m_u, const Loci loc = Loci::center)
{
    // Compute max values for ceilings
    Real gamma = GRMHD::lorentz_calc(G, P, m_p, k, j, i, loc);
    Real ktot =
        Entropy::CalcIdealEntropy(P(m_p.RHO, k, j, i), P(m_p.UU, k, j, i), floors.gamma1);
    Real u_over_rho = P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i);

    // 1. Limit gamma with respect to normal observer
    // TODO ADJUST RHO
    if (gamma > floors.gamma_max) {
        Real f = m::sqrt((SQR(floors.gamma_max) - 1.) / (SQR(gamma) - 1.));
        VLOOP
            P(m_p.U1 + v, k, j, i) *= f;
        // This should be here even though it will be checked & possibly replaced.
        // TODO recalculate direct?  This should preserve existing D...
        P(m_p.RHO, k, j, i) *= gamma / floors.gamma_max;
        P(m_p.UU, k, j, i) *= gamma / floors.gamma_max;
    }

    // 2. Limit the entropy by controlling u, to avoid anomalous cooling from funnel wall
    // Note this technically applies the condition *one step sooner* than legacy, since it
    // operates on the entropy as calculated from current conditions, rather than the
    // value kept from the previous step for calculating dissipation.
    if (ktot > floors.ktot_max) {
        P(m_p.UU, k, j, i) = floors.ktot_max / ktot * P(m_p.UU, k, j, i);
    }

    // 3. Limit the temperature by controlling u.  Can optionally add density instead,
    // implemented in apply_floors
    if (floors.temp_adjust_u &&
        P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i) > floors.u_over_rho_max) {
        P(m_p.UU, k, j, i) = floors.u_over_rho_max * P(m_p.RHO, k, j, i);
    }
}
// TODO(JWM): I don't think that we need the eos object anymore.  gamma1 is now in
// Floors::Prescription via gamma1.
template<typename GeomT>
KOKKOS_INLINE_FUNCTION int determine_floors(const GeomT& G,
    const VariablePack<Real>& P, const VarMap& m_p, const int& k, const int& j,
    const int& i, const Floors::Prescription& floors, Real& rhoflr_max, Real& uflr_max)
{
    // Calculate the different floor values in play:
    // 1. Geometric hard floors, not based on fluid relationships
    // TODO(CEP) can this be cached if it's slow?
    Real rhoflr_geom, uflr_geom;
    if (G.coords.is_spherical()) {
        const GReal r = G.r(k, j, i);
        // r_char sets more aggressive floor close to EH but backs off
        Real rhoscal = (floors.use_r_char) ? 1. / ((r * r) * (1 + r / floors.r_char))
                                           : 1. / m::sqrt(r * r * r);
        rhoflr_geom = m::max(floors.rho_min_geom * rhoscal, floors.rho_min_const);
        uflr_geom = m::max(
            floors.u_min_geom * m::pow(rhoscal, floors.gamma1), floors.u_min_const);
    } else {
        rhoflr_geom = floors.rho_min_const;
        uflr_geom = floors.u_min_const;
    }
    // 2. Magnetization ceilings: impose maximum magnetization sigma = bsq/rho, and
    // inverse beta prop. to bsq/U
    FourVectors Dtmp;
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    Real rhoflr_b, uflr_b;
    // Radius-dependent floors.
    // Used with spherical coordinate system, i.e., G.r(k,j,i) exist
    Real bsq = dot(Dtmp.bcon, Dtmp.bcov);
    rhoflr_b = bsq / floors.bsq_over_rho_max;
    uflr_b = bsq / floors.bsq_over_u_max;

    // Evaluate max U floor, needed for temp ceiling below
    uflr_max = m::max(uflr_geom, uflr_b);

    // Entropy floor on U, experimental
    if (m_p.KTOT >= 0 && floors.use_u_min_entropy)
        uflr_max = m::max(uflr_max, P(m_p.KTOT, k, j, i) *
                                        m::pow(P(m_p.RHO, k, j, i), floors.gamma1) /
                                        (floors.gamma1 - 1.));

    const auto& rho = P(m_p.RHO, k, j, i);
    const auto& u = P(m_p.UU, k, j, i);

    int fflag = 0;
    if (!floors.temp_adjust_u) {
        // 3. Temperature ceiling: impose maximum temperature u/rho
        // Take floors on U into account
        const double rhoflr_temp = m::max(u, uflr_max) / floors.u_over_rho_max;

        // Record hitting temperature ceiling
        fflag |= (rhoflr_temp > rho) * FFlag::TEMP;

        // Evaluate max rho floor
        rhoflr_max = m::max(m::max(rhoflr_geom, rhoflr_b), rhoflr_temp);
    } else {
        // Evaluate max rho floor
        rhoflr_max = m::max(rhoflr_geom, rhoflr_b);
    }

    if (rhoflr_max > rho || uflr_max > u) {
        // Record all the floors that were hit, using bitflags
        // Record Geometric floor hits
        fflag |= (rhoflr_geom > rho) * FFlag::GEOM_RHO;
        fflag |= (uflr_geom > u) * FFlag::GEOM_U;
        // Record Magnetic floor hits
        fflag |= (rhoflr_b > rho) * FFlag::B_RHO;
        fflag |= (uflr_b > u) * FFlag::B_U;
    }

    // Then ceilings, need to record these for FOFC. See real implementation for details
    if (GRMHD::lorentz_calc(G, P, m_p, k, j, i, Loci::center) > floors.gamma_max)
        fflag |= FFlag::GAMMA;

    if ((floors.gamma1 - 1.) * P(m_p.UU, k, j, i) /
            m::pow(P(m_p.RHO, k, j, i), floors.gamma1) >
        floors.ktot_max)
        fflag |= FFlag::KTOT;

    if (floors.temp_adjust_u &&
        (P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i) > floors.u_over_rho_max))
        fflag |= FFlag::TEMP;

    return fflag;
}

#define FLOOR_ONE_ARGS                                                                   \
    const GeomT &G, const VariablePack<Real>&P, const VarMap &m_p,               \
        const Microphysics::EOS::EOS &eos, const Real gam, const int &k, const int &j,   \
        const int &i, const Real &rhoflr_max, const Real &uflr_max,                      \
        const VariablePack<Real>&U, const VarMap &m_u

/**
 * Apply floors of several types in determining how to add mass and internal energy to
 * preserve stability. All floors which might apply are recorded separately, then
 * mass/energy are added *in normal observer frame*
 *
 * @return pflag: in NOF, a number <32 representing any failure of the U->P solve.
 * Otherwise 0.
 */
template<InjectionFrame frame>
struct ApplyFloors;

template<>
struct ApplyFloors<InjectionFrame::fluid> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    P(m_p.RHO, k, j, i) += m::max(0., rhoflr_max - P(m_p.RHO, k, j, i));
    P(m_p.UU, k, j, i) += m::max(0., uflr_max - P(m_p.UU, k, j, i));

    // Indicates no primitive variable inversion was performed
    return -1;
}
};

template<>
struct ApplyFloors<InjectionFrame::drift> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    // Drift frame floors. Refer to Appendix B3 in https://doi.org/10.1093/mnras/stx364
    // (hereafter R17)
    const Real lapse2 = 1. / (-G.gcon(Loci::center, j, i, 0, 0));
    double beta[GR_DIM] = {0};
    beta[1] = lapse2 * G.gcon(Loci::center, j, i, 0, 1);
    beta[2] = lapse2 * G.gcon(Loci::center, j, i, 0, 2);
    beta[3] = lapse2 * G.gcon(Loci::center, j, i, 0, 3);

    // Fluid quantities (four velocities have been computed above)
    const Real rho = P(m_p.RHO, k, j, i);
    const Real uu = P(m_p.UU, k, j, i);
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    const Real pg = eos.PressureFromDensityInternalEnergy(rho, uu / rho, lambda);
    const Real w_old = m::max(rho + uu + pg, SMALL_NUM);

    // Normal observer magnetic field
    Real Bcon[GR_DIM] = {0};
    Real Bcov[GR_DIM] = {0};
    if (m_p.B1 >= 0) {
        Bcon[0] = 0;
        Bcon[1] = P(m_p.B1, k, j, i);
        Bcon[2] = P(m_p.B2, k, j, i);
        Bcon[3] = P(m_p.B3, k, j, i);
    }
    DLOOP2
        Bcov[mu] += G.gcov(Loci::center, j, i, mu, nu) * Bcon[nu];
    const Real Bsq = m::max(dot(Bcon, Bcov), SMALL_NUM);
    const Real B_mag = m::sqrt(Bsq);

    // Get four-vectors again
    FourVectors Dtmp;
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);

    // Normal observer fluid momentum
    Real Qcov[GR_DIM] = {0};
    Qcov[0] = w_old * Dtmp.ucon[0] * Dtmp.ucov[0] + pg;
    Qcov[1] = w_old * Dtmp.ucon[0] * Dtmp.ucov[1];
    Qcov[2] = w_old * Dtmp.ucon[0] * Dtmp.ucov[2];
    Qcov[3] = w_old * Dtmp.ucon[0] * Dtmp.ucov[3];

    // Momentum along magnetic field lines (must be held constant)
    double QdotB = dot(Bcon, Qcov);

    // Initial parallel velocity (refer R17 Eqn B10)
    Real vpar = QdotB / (B_mag * w_old * Dtmp.ucon[0] * Dtmp.ucon[0]);

    Real ucon_dr[GR_DIM] = {0};
    // t-component of drift velocity (refer R17 Eqn B13)
    ucon_dr[0] = 1. / m::sqrt(1. / (Dtmp.ucon[0] * Dtmp.ucon[0]) + vpar * vpar);
    // spatial components of drift velocity (refer R17 Eqn B11)
    VLOOP
        ucon_dr[1 + v] = Dtmp.ucon[1 + v] * (ucon_dr[0] / Dtmp.ucon[0]) -
                         (vpar * Bcon[1 + v] * ucon_dr[0] / B_mag);

    // Update rho, uu and compute new enthalpy
    P(m_p.RHO, k, j, i) = m::max(rho, rhoflr_max);
    P(m_p.UU, k, j, i) = m::max(uu, uflr_max);
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    const Real pg_new = eos.PressureFromDensityInternalEnergy(
        P(m_p.RHO, k, j, i), P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i), lambda);
    const Real w_new = P(m_p.RHO, k, j, i) + P(m_p.UU, k, j, i) + pg_new;

    // New parallel velocity (refer R17 Eqn B14)
    const Real x = (2. * QdotB) / (B_mag * w_new * ucon_dr[0]);
    vpar = x / (1 + m::sqrt(1 + x * x)) * (1. / ucon_dr[0]);

    // New fluid four velocity (refer R17 Eqns B13 and B11)
    Dtmp.ucon[0] = 1. / m::sqrt(1 / (ucon_dr[0] * ucon_dr[0]) - vpar * vpar);
    VLOOP
        Dtmp.ucon[1 + v] = ucon_dr[1 + v] * (Dtmp.ucon[0] / ucon_dr[0]) +
                           (vpar * Bcon[1 + v] * Dtmp.ucon[0] / B_mag);
    G.lower(Dtmp.ucon, Dtmp.ucov, k, j, i, Loci::center);

    // New velocity primitives
    P(m_p.U1, k, j, i) = Dtmp.ucon[1] + (beta[1] * Dtmp.ucon[0]);
    P(m_p.U2, k, j, i) = Dtmp.ucon[2] + (beta[2] * Dtmp.ucon[0]);
    P(m_p.U3, k, j, i) = Dtmp.ucon[3] + (beta[3] * Dtmp.ucon[0]);
    return -1;
}
};

// There's a way to avoid code duplication here, but it imposes more template madness
// on everyone else by templating floors *again*, and we don't need the convex set
template<>
struct ApplyFloors<InjectionFrame::normal_onedw> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    // Add the material in the normal observer frame.
    // 1. Calculate how much material we're adding.
    // By using the existing velocities for the rho*u^0 and T^0_0 contributions,
    // We produce a guaranteed overestimate (since NOF floors will slow the material,
    // reducing the Lorentz factor)
    const Real rho_add = m::max(0., rhoflr_max - P(m_p.RHO, k, j, i));
    const Real u_add = m::max(0., uflr_max - P(m_p.UU, k, j, i));
    // const Real uvec[NVEC] = {P(m_p.U1, k, j, i), P(m_p.U2, k, j, i), P(m_p.U3, k, j,
    // i)};
    const Real uvec[NVEC] = {0.};
    const Real B[NVEC] = {0.};

    // 2. Calculate the increase in conserved mass/energy corresponding to the new
    // material.
    Real rho_ut, T[GR_DIM];
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    GRMHD::p_to_u_mhd(
        G, rho_add, u_add, uvec, B, eos, lambda, k, j, i, rho_ut, T, Loci::center);

    // 3. Add new conserved mass/energy to the current "conserved" state.
    U(m_u.RHO, k, j, i) += rho_ut;
    U(m_u.UU, k, j, i) += T[0]; // Actually T^0_0 + rho u^t
    if (m_u.YE >= 0) U(m_u.YE, k, j, i) += rho_ut * lambda[0];
    // Also add to the local primitives to produce a better guess
    P(m_p.RHO, k, j, i) += rho_add;
    P(m_p.UU, k, j, i) += u_add;

    // Recover primitive variables from conserved versions
    return Inverter::u_to_p<Inverter::Type::onedw>(
        G, U, m_u, eos, k, j, i, P, m_p, Loci::center, 8, 1e-8);
}
};

template<>
struct ApplyFloors<InjectionFrame::normal_kastaun> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    // Add the material in the normal observer frame.
    // 1. Calculate how much material we're adding.
    const Real rho_add = m::max(0., rhoflr_max - P(m_p.RHO, k, j, i));
    const Real u_add = m::max(0., uflr_max - P(m_p.UU, k, j, i));
    // We compute rho u^0 and T^00 using the existing velocities to determine Lorentz
    // factor. This is a guaranteed overestimate of the fluid contributions to these
    // quantities
    // const Real uvec[NVEC] = {P(m_p.U1, k, j, i), P(m_p.U2, k, j, i), P(m_p.U3, k, j,
    // i)};
    // Alternatively, add less than will produce our floored values
    const Real uvec[NVEC] = {0.};
    const Real B[NVEC] = {0.};

    // 2. Calculate the increase in conserved mass/energy corresponding to the new
    // material.
    Real rho_ut, T[GR_DIM];
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    GRMHD::p_to_u_mhd(
        G, rho_add, u_add, uvec, B, eos, lambda, k, j, i, rho_ut, T, Loci::center);

    // 3. Add new conserved mass/energy to the current "conserved" state.
    // (no need to modify the guess for Kastaun, esp once we sync mu)
    U(m_u.RHO, k, j, i) += rho_ut;
    U(m_u.UU, k, j, i) += T[0]; // Actually T^0_0 + rho u^t
    if (m_u.YE >= 0) U(m_u.YE, k, j, i) += rho_ut * lambda[0];

    // Recover new primitive variables
    return Inverter::u_to_p<Inverter::Type::kastaun>(
        G, U, m_u, eos, k, j, i, P, m_p, Loci::center, 25, 1e-14);
}
};

template<>
struct ApplyFloors<InjectionFrame::normal_kastaun_eenough> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    // Add the material in the normal observer frame.
    // 1. Calculate our minimum viable primitive variable state
    const Real rho = m::max(rhoflr_max, P(m_p.RHO, k, j, i));
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);

    // If entropy is present & u dips below a floor, use it as a minimum in addition to
    // the floor
    const Real u =
        ((m_p.KTOT >= 0) && (P(m_p.UU, k, j, i) < uflr_max))
            ? m::max(P(m_p.KTOT, k, j, i) * m::pow(P(m_p.RHO, k, j, i), gam) / (gam - 1.),
                  uflr_max)
            : m::max(uflr_max, P(m_p.UU, k, j, i));
    Real uvec[NVEC] = {P(m_p.U1, k, j, i), P(m_p.U2, k, j, i), P(m_p.U3, k, j, i)};
    Real B[NVEC] = {0.};
    if (m_p.B1 >= 0) {
        B[V1] = P(m_p.B1, k, j, i);
        B[V2] = P(m_p.B2, k, j, i);
        B[V3] = P(m_p.B3, k, j, i);
    }

    // If the velocity is a guess because the solve failed...
    if (P(m_p.RHO, k, j, i) <= 0. || P(m_p.UU, k, j, i) <= 0.) {
        // 1a. What velocity conserves momentum?  Calculate it.
        const Real tol = 1e-14;
        const Real W = GRMHD::lorentz_calc(G, uvec, k, j, i, Loci::center);
        auto f = [&](Real iW)
        {
            // Rescale velocity
            Real gamma_fac = m::sqrt((SQR(1. / iW) - 1.) / (SQR(W) - 1.));
            const Real uv[NVEC] = {
                gamma_fac * uvec[0], gamma_fac * uvec[1], gamma_fac * uvec[2]};
            // Calculate tensor (we only need T1)
            Real rho_ut, T[GR_DIM];
            GRMHD::p_to_u_mhd(G, rho, u, uv, B, eos, lambda, k, j, i, rho_ut, T);
            // Check that it matches
            return (T[1] - U(m_u.U1, k, j, i)) / U(m_u.U1, k, j, i);
        };

        // Rootfind for iW that would have produced the current T01
        bool e_solve_failed = false;
        Real iWm = 1 / m::min(W, 50.), iWp = 1.;
        Real iW;
        if (f(iWp) * f(iWm) > 0.) {
            e_solve_failed = true;
        } else {
            Real iWc = (iWp + iWm) / 2.;
            for (int i = 0; i < 100; i++) {
                Real resv = m::abs(f(iWc));
                if ((resv < tol) || (m::abs((iWp - iWm) / 2) < tol) || i > 90) {
                    iW = iWc;
                    e_solve_failed = (resv > tol);
                    break;
                }
                // Same sign as right side -> center now right side
                if (f(iWc) * f(iWp) > 0.)
                    iWp = iWc;
                else // default to shifting window up -> slower
                    iWm = iWc;
                iWc = (iWm + iWp) / 2.;
            }
        }
        if (!e_solve_failed) {
            const Real gamma_fac = m::sqrt((SQR(1. / iW) - 1.) / (SQR(W) - 1.));
            uvec[0] *= gamma_fac;
            uvec[1] *= gamma_fac;
            uvec[2] *= gamma_fac;
        } // otherwise we just leave it.  TODO zero?
    }

    // 2. Calculate the corresponding conserved state
    Real rho_ut, T[GR_DIM];
    GRMHD::p_to_u_mhd(G, rho, u, uvec, B, eos, lambda, k, j, i, rho_ut, T, Loci::center);

    // 3. Add new conserved mass/energy to the current "conserved" state.
    // (no need to modify the guess for Kastaun, esp once we sync mu)
    U(m_u.RHO, k, j, i) = rho_ut;
    U(m_u.UU, k, j, i) = T[0]; // Actually T^0_0 + rho u^t

    // 4. Attempt to recover new primitive variables
    return Inverter::u_to_p<Inverter::Type::kastaun>(
        G, U, m_u, eos, k, j, i, P, m_p, Loci::center, 25, 1e-14);
}
};

// These are implemented as special cases in the kernel in floors_impl.hpp
// We define them here as no-ops so they resolve in the general template call-through
template<>
struct ApplyFloors<InjectionFrame::mixed_fluid_normal> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    return -1;
}
};
template<>
struct ApplyFloors<InjectionFrame::mixed_normal_drift> {
template<typename GeomT>
static KOKKOS_INLINE_FUNCTION int apply(FLOOR_ONE_ARGS)
{
    return -1;
}
};

/**
 * apply_floors<frame>(G, ...) forwards to ApplyFloors<frame>::apply, with GeomT deduced
 * from G.  A struct per frame, as for Inverter::UtoP: C++ can't partially specialize a
 * function template.
 */
template<InjectionFrame frame, typename GeomT>
KOKKOS_INLINE_FUNCTION int apply_floors(FLOOR_ONE_ARGS)
{
    return ApplyFloors<frame>::apply(
        G, P, m_p, eos, gam, k, j, i, rhoflr_max, uflr_max, U, m_u);
}

// KOKKOS_INLINE_FUNCTION rho_to_slow()
// {
//     const Real rhoh_denom_max = SQR(floors.gamma_max) *
//                                 m::sqrt(1 - 1 / SQR(floors.gamma_max));

//     //const Real rho = std::max(P(m_p.RHO, k, j, i), rhoflr_max);
//     //const Real u = std::max(P(m_p.UU, k, j, i), uflr_max);
//     const Real rho = P(m_p.RHO, k, j, i);
//     const Real u = P(m_p.UU, k, j, i);
//     const Real rhoh = rho + gam * u;
//     const Real alpha  = 1. / m::sqrt(-G.gcon(Loci::center, j, i, 0, 0));
//     const Real a_over_g = alpha / G.gdet(Loci::center, j, i);
//     Real Scov[3] = {U(m_u.U1, k, j, i) * a_over_g,
//                     U(m_u.U2, k, j, i) * a_over_g,
//                     U(m_u.U3, k, j, i) * a_over_g};
//     Real Scon[3];
//     Real gupper[GR_DIM][GR_DIM], glower[GR_DIM][GR_DIM];
//     G.gcon(Loci::center, j, i, gupper);
//     G.gcov(Loci::center, j, i, glower);
//     Scon[0] = ((gupper[1][1] - gupper[0][1]*gupper[0][1]/gupper[0][0])*Scov[0] +
//                 (gupper[1][2] - gupper[0][1]*gupper[0][2]/gupper[0][0])*Scov[1] +
//                 (gupper[1][3] - gupper[0][1]*gupper[0][3]/gupper[0][0])*Scov[2]);

//     Scon[1] = ((gupper[2][1] - gupper[0][2]*gupper[0][1]/gupper[0][0])*Scov[0] +
//                 (gupper[2][2] - gupper[0][2]*gupper[0][2]/gupper[0][0])*Scov[1] +
//                 (gupper[2][3] - gupper[0][2]*gupper[0][3]/gupper[0][0])*Scov[2]);

//     Scon[2] = ((gupper[3][1] - gupper[0][3]*gupper[0][1]/gupper[0][0])*Scov[0] +
//                 (gupper[3][2] - gupper[0][3]*gupper[0][2]/gupper[0][0])*Scov[1] +
//                 (gupper[3][3] - gupper[0][3]*gupper[0][3]/gupper[0][0])*Scov[2]);
//     Real Ssq = 0.0;
//     SPACELOOP(ii) Ssq += Scon[ii] * Scov[ii];

//     const Real rhoh_min = m::sqrt(Ssq) / rhoh_denom_max;
//     if (rhoh < rhoh_min) {
//         fflagl |= Floors::FFlag::INVERTER_GAMMA;
//         // Proportional increases to rho,u preserve temperature
//         // TODO could play with this ratio
//         P(m_p.RHO, k, j, i) = rho * rhoh_min/rhoh;
//         P(m_p.UU, k, j, i) = u * rhoh_min/rhoh;

//         Real Bvec[] = {0.0, 0.0, 0.0};
//         SPACELOOP(ii) Bvec[ii] = P(m_u.B1 + ii, k, j, i) * alpha;
//         Real BdotS = 0.;
//         SPACELOOP(ii) BdotS += Bvec[ii] * Scov[ii];
//         Real Bsq = 0.;
//         SPACELOOP2(ii, jj) Bsq += glower[ii + 1][jj + 1] * Bvec[ii] * Bvec[jj];
//         Real Sparsq = BdotS * BdotS / Bsq;
//         Real Sperpsq = Ssq - Sparsq;
//         Real Spar[3], Sperp[3];
//         SPACELOOP(ii) Spar[ii] = BdotS * Bvec[ii] / Bsq;
//         SPACELOOP(ii) Sperp[ii] = Scon[ii] - Spar[ii];

//         auto func_W = [&] (Real W) {
//             const Real rhohW2 = rhoh_min * W * W;
//             return Sparsq / SQR(rhohW2) +
//             Sperpsq / SQR(rhohW2 + Bsq) +
//             1. / (W * W) - 1.;
//         };

//         Real zm = 1.;
//         Real zp = floors.gamma_max;
//         Real z = 0.5*(zm + zp);

//         Real fm = func_W(zm);
//         Real fp = func_W(zp);

//         bool vel_solve_failed = false;
//         for (int iter = 0; iter < 30; ++iter) {
//             z =  (zm*fp - zp*fm) / (fp-fm);  // linear interpolation to point f(z)=0
//             Real f = func_W(z);
//             // Quit if convergence reached
//             if ((m::abs(f) < 1e-8) || (m::abs(zm-zp) < 1e-10)) {
//                 // Return failure if out of tolerance
//                 vel_solve_failed = m::abs(f) > 1e-8;
//                 break;
//             }
//             // assign zm-->zp if root bracketed by [z,zp]
//             if (f*fp < 0.0) {
//                 zm = zp;
//                 fm = fp;
//                 zp = z;
//                 fp = f;
//             } else {  // assign zp-->z if root bracketed by [zm,z]
//                 fm = 0.5*fm; // 1/2 comes from "Illinois algorithm" to accelerate
//                 convergence zp = z; fp = f;
//             }
//         }

//         SPACELOOP(ii) P(m_p.U1+ii, k, j, i) = z * (Spar[ii] / (rhoh_min * z * z) +
//                                                 Sperp[ii] / (rhoh_min * z * z + Bsq));
//         // TODO(CEP) record when solve fails?
//         // TODO(CEP) Fallthrough
//     }
// }

/**
 * Apply just the geometric floors to a set of local primitives.
 * Specifically called after reconstruction when using non-TVD schemes, e.g. WENO5.
 * Reimplemented to be fast and fit the general prim_to_flux calling convention, including
 * geometry locations
 *
 * @return fflag: since no inversion is performed, this just returns a flag representing
 * which geometric floors were hit
 *
 * NOT LOCKSTEP: Operates on and respects primitives *only*
 */
template<typename GeomT, typename Global>
KOKKOS_INLINE_FUNCTION int apply_geo_floors(const GeomT& G, Global& P,
    const VarMap& m, const int& k, const int& j, const int& i,
    const Floors::Prescription& floors, const Loci loc = Loci::center)
{
    // Apply only the geometric floors
    Real rhoflr_geom, uflr_geom;
    if (G.coords.is_spherical()) {
        const GReal r = G.r(0, j, i);
        // r_char sets more aggressive floor close to EH but backs off
        Real rhoscal = (floors.use_r_char) ? 1. / ((r * r) * (1 + r / floors.r_char))
                                           : 1. / m::sqrt(r * r * r);
        rhoflr_geom = m::max(floors.rho_min_geom * rhoscal, floors.rho_min_const);
        uflr_geom = m::max(
            floors.u_min_geom * m::pow(rhoscal, floors.gamma1), floors.u_min_const);
    } else {
        rhoflr_geom = floors.rho_min_const;
        uflr_geom = floors.u_min_const;
    }

    int fflag = 0;
    // Record all the floors that were hit, using bitflags
    // Record Geometric floor hits
    fflag |= (rhoflr_geom > P(m.RHO, k, j, i)) * FFlag::GEOM_RHO_FLUX;
    fflag |= (uflr_geom > P(m.UU, k, j, i)) * FFlag::GEOM_U_FLUX;

    P(m.RHO, k, j, i) += m::max(0., rhoflr_geom - P(m.RHO, k, j, i));
    P(m.UU, k, j, i) += m::max(0., uflr_geom - P(m.UU, k, j, i));
    // These are a last-ditch *after* the usual floor applications.  Keep them stable
    if (fflag) {
        P(m.U1, k, j, i) = 0.;
        P(m.U2, k, j, i) = 0.;
        P(m.U3, k, j, i) = 0.;
    }

    // These are a last-ditch *after* the usual floor applications.  Keep them stable
    if (fflag) {
        P(m.U1, k, j, i) = 0.;
        P(m.U2, k, j, i) = 0.;
        P(m.U3, k, j, i) = 0.;
    }

    return fflag;
}

template<typename GeomT, typename Global>
KOKKOS_INLINE_FUNCTION int determine_geo_floors(const GeomT& G, Global& P,
    const VarMap& m, const int& k, const int& j, const int& i,
    const Floors::Prescription& floors, Real& rhoflr_geom, Real& uflr_geom,
    const Loci loc = Loci::center)
{
    // Apply only the geometric floors
    if (G.coords.is_spherical()) {
        const GReal r = G.r(0, j, i);
        // r_char sets more aggressive floor close to EH but backs off
        Real rhoscal = (floors.use_r_char) ? 1. / ((r * r) * (1 + r / floors.r_char))
                                           : 1. / m::sqrt(r * r * r);
        rhoflr_geom = m::max(floors.rho_min_geom * rhoscal, floors.rho_min_const);
        uflr_geom = m::max(
            floors.u_min_geom * m::pow(rhoscal, floors.gamma1), floors.u_min_const);
    } else {
        rhoflr_geom = floors.rho_min_const;
        uflr_geom = floors.u_min_const;
    }

    // TODO(CEP) really needed?  Not used in the only call
    int fflag = 0;
    // Record all the floors that were hit, using bitflags
    // Record Geometric floor hits
    fflag |= (rhoflr_geom > P(m.RHO, k, j, i)) * FFlag::GEOM_RHO_FLUX;
    fflag |= (uflr_geom > P(m.UU, k, j, i)) * FFlag::GEOM_U_FLUX;

    // if(m.U1_RAD >= 0){
    //     fflag |= (floors.urad_floor > P(m.UU_RAD, k, j, i)) * FFlag::GEOM_RHO_FLUX;
    // }
    return fflag;
}

} // Floors
