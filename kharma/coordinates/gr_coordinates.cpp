/*
 *  File: gr_coordinates.cpp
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

/*
 * Coordinate functions for GR
 */

#include "gr_coordinates.hpp"

// This needs to be included only here -- it requires full-formed Parthenon
// types, which are not available when importing this file's header
#include "types.hpp"

#if FAST_CARTESIAN
/**
 * Fast Cartesian GRCoordinates objects just use the underlying UniformCartesian object
 * for everything
 */
GRCoordinates::GRCoordinates(const RegionSize& rs, ParameterInput* pin)
    : UniformCartesian(rs, pin)
{}
GRCoordinates::GRCoordinates(const GRCoordinates& src, int coarsen)
    : UniformCartesian(src, coarsen)
{}
#else
/**
 * Construct a GRCoordinates object with a transformation according to preferences set in
 * the package.  Positions only: the metric is filled into the KGeometry package's fields.
 */
GRCoordinates::GRCoordinates(const RegionSize& rs, ParameterInput* pin)
    : UniformCartesian(rs, pin)
    , coords(pin)
{}

GRCoordinates::GRCoordinates(const GRCoordinates& src, int coarsen)
    : UniformCartesian(src, coarsen)
    , coords(src.coords)
{}
#endif // FAST_CARTESIAN