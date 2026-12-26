/*
 *  File: reductions_variables.hpp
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

#include "decs.hpp"
#include "types.hpp"

// phoebus includes
#include "microphysics/eos_kharma/eos_kharma.hpp"
#include "phoebus_utils/variables.hpp"

#include "emhd.hpp"
#include "flux_functions.hpp"

// Arguments to computing any variable defined below
#define REDUCE_FUNCTION_ARGS                                                             \
    const GeomT &G, const VariablePack<Real>&P, const VarMap &m_p,                       \
        const VariablePack<Real>&U, const VarMap &m_u, const VariableFluxPack<Real>&F,   \
        const VarMap &m_f, const VariablePack<Real>&cmax, const VariablePack<Real>&cmin, \
        const EMHD::EMHD_parameters &emhd_params, const Microphysics::EOS::EOS &eos,     \
        const int &k, const int &j, const int &i
// Call for passing a particular block's values
#define REDUCE_FUNCTION_CALL                                                             \
    G, P(b), m_p, U(b), m_u, F(b), m_f, cmax(b), cmin(b), emhd_params, eos, k, j, i

using namespace parthenon;

namespace Reductions
{

// Add any new reduction variables to this list, then implementations below
// Not elegant, but fast & portable.
// HIPCC doesn't like passing function pointers as we used to do,
// and it doesn't vectorize anyway. Look forward to more of this pattern in the code
enum class Var {
    phi,
    bsq,
    gas_pressure,
    beta,
    rhou0,
    mix_T00,
    mix_T01,
    mix_T02,
    mix_T03,
    abs_rhou0,
    abs_mix_T00,
    abs_mix_T01,
    abs_mix_T02,
    abs_mix_T03,
    mdot,
    edot,
    ldot,
    mdot_flux,
    edot_flux,
    ldot_flux,
    eht_lum,
    jet_lum,
    nan_ctop,
    zero_ctop,
    neg_rho,
    neg_u,
    neg_rhout,
    Uflux1RHO,
    Uflux1UU,
    Uflux1U1,
    Uflux1U2,
    Uflux1U3,
    Uflux2RHO,
    Uflux2UU,
    Uflux2U1,
    Uflux2U2,
    Uflux2U3,
    Uflux3RHO,
    Uflux3UU,
    Uflux3U1,
    Uflux3U2,
    Uflux3U3,
    rhou0add,
    T00add,
    T01add,
    T02add,
    T03add,
    rhou0sub,
    T00sub,
    T01sub,
    T02sub,
    T03sub,
    rhou0change,
    T00change,
    T01change,
    T02change,
    T03change
};

// Tag selecting a reduction variable.  Each variable below is an overload of
// reduction_var on VarTag<var>, templated on the geometry type: function templates
// can't be partially specialized, so a Var specialization couldn't also take GeomT.
template<Var T>
struct VarTag {};

// Can also sum the hemispheres independently to be fancy (TODO?)
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::phi>, REDUCE_FUNCTION_ARGS)
{
    // \Phi == \int |*F^1^0| * gdet * dx2 * dx3 == \int |B1| * gdet * dx2 * dx3
    return 0.5 * m::abs(U(m_u.B1, k, j, i)); // factor of gdet already in cons.B
}

// Basic variables
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::bsq>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    return dot(Dtmp.bcon, Dtmp.bcov);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::gas_pressure>, REDUCE_FUNCTION_ARGS)
{
    const Real sie = P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i);
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    return eos.PressureFromDensityInternalEnergy(P(m_p.RHO, k, j, i), sie, lambda);
    // return (gam - 1) * P(m_p.UU, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::beta>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    const Real sie = P(m_p.UU, k, j, i) / P(m_p.RHO, k, j, i);
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    const Real Pg =
        eos.PressureFromDensityInternalEnergy(P(m_p.RHO, k, j, i), sie, lambda);
    return Pg / (0.5 * (dot(Dtmp.bcon, Dtmp.bcov) + SMALL_NUM));
}

// Stuff that should be conserved
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::rhou0>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.RHO, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mix_T00>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.UU, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mix_T01>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.U1, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mix_T02>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.U2, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mix_T03>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.U3, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::abs_rhou0>, REDUCE_FUNCTION_ARGS)
{
    return m::abs(U(m_u.RHO, k, j, i));
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::abs_mix_T00>, REDUCE_FUNCTION_ARGS)
{
    return m::abs(U(m_u.UU, k, j, i));
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::abs_mix_T01>, REDUCE_FUNCTION_ARGS)
{
    return m::abs(U(m_u.U1, k, j, i));
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::abs_mix_T02>, REDUCE_FUNCTION_ARGS)
{
    return m::abs(U(m_u.U2, k, j, i));
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::abs_mix_T03>, REDUCE_FUNCTION_ARGS)
{
    return m::abs(U(m_u.U3, k, j, i));
}

// Accretion rates: return a zone's contribution to the surface integral
// forming each rate measurement.
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mdot>, REDUCE_FUNCTION_ARGS)
{
    Real ucon[GR_DIM];
    GRMHD::calc_ucon(G, P, m_p, k, j, i, Loci::center, ucon);
    // \dot{M} == \int rho * u^1 * gdet * dx2 * dx3
    return -P(m_p.RHO, k, j, i) * ucon[X1DIR] * G.gdet(Loci::center, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::edot>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    Real T1[GR_DIM];
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    Flux::calc_tensor(P, m_p, Dtmp, emhd_params, eos, k, j, i, X1DIR, T1);
    // \dot{E} == \int - T^1_0 * gdet * dx2 * dx3
    return -T1[X0DIR] * G.gdet(Loci::center, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::ldot>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    Real T1[GR_DIM];
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    Flux::calc_tensor(P, m_p, Dtmp, emhd_params, eos, k, j, i, X1DIR, T1);
    // \dot{L} == \int T^1_3 * gdet * dx2 * dx3
    return T1[X3DIR] * G.gdet(Loci::center, j, i);
}

// Then we can define the same with fluxes.
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::mdot_flux>, REDUCE_FUNCTION_ARGS)
{
    return -F.flux(X1DIR, m_u.RHO, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::edot_flux>, REDUCE_FUNCTION_ARGS)
{
    // flux(UU) == (T^1_0 + rho*u^1) * gdet,
    // so this is -T^1_0 * gdet,
    // with the same sign convention as Var::edot above
    return -(F.flux(X1DIR, m_u.UU, k, j, i) - F.flux(X1DIR, m_u.RHO, k, j, i));
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::ldot_flux>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.U3, k, j, i);
}

// Amount of conserved fluid vars added to grid/subtracted from grid
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::rhou0add>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.RHOADD, k, j, i) > 0. ? U(m_u.RHOADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T00add>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T0ADD, k, j, i) > 0. ? U(m_u.T0ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T01add>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T1ADD, k, j, i) > 0. ? U(m_u.T1ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T02add>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T2ADD, k, j, i) > 0. ? U(m_u.T2ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T03add>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T3ADD, k, j, i) > 0. ? U(m_u.T3ADD, k, j, i) : 0.;
}

template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::rhou0sub>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.RHOADD, k, j, i) < 0. ? U(m_u.RHOADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T00sub>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T0ADD, k, j, i) < 0. ? U(m_u.T0ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T01sub>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T1ADD, k, j, i) < 0. ? U(m_u.T1ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T02sub>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T2ADD, k, j, i) < 0. ? U(m_u.T2ADD, k, j, i) : 0.;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T03sub>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T3ADD, k, j, i) < 0. ? U(m_u.T3ADD, k, j, i) : 0.;
}
// Total change as a check
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::rhou0change>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.RHOADD, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T00change>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T0ADD, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T01change>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T1ADD, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T02change>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T2ADD, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::T03change>, REDUCE_FUNCTION_ARGS)
{
    return U(m_u.T3ADD, k, j, i);
}

// Fluxes of conserved fluid vars, X1
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux1RHO>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.RHO, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux1UU>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.UU, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux1U1>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.U1, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux1U2>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.U2, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux1U3>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X1DIR, m_u.U3, k, j, i);
}

// Fluxes of conserved fluid vars, X2
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux2RHO>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X2DIR, m_u.RHO, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux2UU>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X2DIR, m_u.UU, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux2U1>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X2DIR, m_u.U1, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux2U2>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X2DIR, m_u.U2, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux2U3>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X2DIR, m_u.U3, k, j, i);
}

// Fluxes of conserved fluid vars, X3
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux3RHO>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X3DIR, m_u.RHO, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux3UU>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X3DIR, m_u.UU, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux3U1>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X3DIR, m_u.U1, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux3U2>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X3DIR, m_u.U2, k, j, i);
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::Uflux3U3>, REDUCE_FUNCTION_ARGS)
{
    return F.flux(X3DIR, m_u.U3, k, j, i);
}

// Luminosity proxy from Porth et al 2019 (eq. 18):
// L == \int j * gdet * dx1 * dx2 * dx3, over r_eh < r < rmax, theta_min < th < theta_max
// (see Reductions::EHTLumProxy)
// j == rho^3 / p^2 * exp(-C * (rho^2 / (B * p^2))^(1/3))
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::eht_lum>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    Real rho = P(m_p.RHO, k, j, i);
    // Real Pg = (gam - 1.) * P(m_p.UU, k, j, i);
    Real sie = P(m_p.UU, k, j, i) / rho;
    Real lambda[2];
    fill_eos_lambda(P, m_p, k, j, i, lambda);
    Real Pg = eos.PressureFromDensityInternalEnergy(rho, sie, lambda);
    Real Bmag = m::sqrt(dot(Dtmp.bcon, Dtmp.bcov));
    Real j_eht =
        rho * rho * rho / Pg / Pg * m::exp(-0.2 * m::cbrt(rho * rho / (Bmag * Pg * Pg)));
    return j_eht * G.gdet(Loci::center, j, i);
}

// Jet power: zone's contribution to the outward energy flux, minus the rest-mass
// energy flux, summed only over magnetically-dominated (sigma = b^2/rho > 1) zones.
// Meant to be summed over a shell, see Reductions::JetLumAtEH/JetLumAtR
// P_jet == \int (-T^1_0 - rho * u^1) * gdet * dx2 * dx3, for sigma > 1
// TODO version w/E&M power only.  Needs "calc_tensor_EM"
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::jet_lum>, REDUCE_FUNCTION_ARGS)
{
    FourVectors Dtmp;
    Real T1[GR_DIM];
    GRMHD::calc_4vecs(G, P, m_p, k, j, i, Loci::center, Dtmp);
    const Real sigma = (dot(Dtmp.bcon, Dtmp.bcov) / P(m_p.RHO, k, j, i));
    if (sigma > 1.) {
        Flux::calc_tensor(P, m_p, Dtmp, emhd_params, eos, k, j, i, X1DIR, T1);
        return (-T1[X0DIR] - P(m_p.RHO, k, j, i) * Dtmp.ucon[X1DIR]) *
               G.gdet(Loci::center, j, i);
    } else {
        return 0.;
    }
}

// Diagnostics.  Still have to return Real so we get creative.
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::zero_ctop>, REDUCE_FUNCTION_ARGS)
{
    Real is_zero = 0;
    VLOOP {
        if (m::max(cmax(v, k, j, i), cmin(v, k, j, i)) <= 0. && cmax.GetDim(v + 1) != 1) {
            is_zero = 1.; // once per zone
#if DEBUG
#ifndef KOKKOS_ENABLE_SYCL
            printf("ctop zero at %d %d %d along dir %d\n", i, j, k, v + 1);
#endif
#endif
        }
    }

    return is_zero;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::nan_ctop>, REDUCE_FUNCTION_ARGS)
{
    Real is_nan = 0.;
    VLOOP {
        if (m::isnan(m::max(cmax(v, k, j, i), cmin(v, k, j, i))) &&
            cmax.GetDim(v + 1) != 1) {
            is_nan = 1.;
#if DEBUG
#ifndef KOKKOS_ENABLE_SYCL
            printf("ctop NaN at %d %d %d along dir %d\n", i, j, k, v + 1);
#endif
#endif
        }
    }

    return is_nan;
}

template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::neg_rhout>, REDUCE_FUNCTION_ARGS)
{
    Real is_neg = 0.;
    if (U(m_u.RHO, k, j, i) < 0.) {
        is_neg = 1.;
#if DEBUG
#ifndef KOKKOS_ENABLE_SYCL
        printf("Negative rho*u^0 (cons.rho) at %d %d %d\n", i, j, k);
#endif
#endif
    }
    return is_neg;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::neg_u>, REDUCE_FUNCTION_ARGS)
{
    Real is_neg = 0.;
    if (P(m_p.UU, k, j, i) < 0.) {
        is_neg = 1.;
#if DEBUG
#ifndef KOKKOS_ENABLE_SYCL
        printf("Negative internal energy (prims.u) at %d %d %d\n", i, j, k);
#endif
#endif
    }
    return is_neg;
}
template<typename GeomT>
KOKKOS_INLINE_FUNCTION Real reduction_var(VarTag<Var::neg_rho>, REDUCE_FUNCTION_ARGS)
{
    Real is_neg = 0.;
    if (P(m_p.RHO, k, j, i) < 0.) {
        is_neg = 1.;
#if DEBUG
#ifndef KOKKOS_ENABLE_SYCL
        printf("Negative density (prims.rho) at %d %d %d\n", i, j, k);
#endif
#endif
    }
    return is_neg;
}

}

#undef REDUCE_FUNCTION_ARGS
