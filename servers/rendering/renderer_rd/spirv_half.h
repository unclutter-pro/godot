/**************************************************************************/
/*  spirv_half.h                                                          */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "core/templates/vector.h"

// The shader cache only knows the source of a shader. Has to be raised whenever the result of what follows changes.
constexpr int SPIRV_HALF_VERSION = 1;

// Rewrites a fragment shader so that it reckons in 16-bit floats wherever that can't be seen.
//
// Two passes over the module decide where that is:
// - Forward: which values can each instruction take? What is read from buffers or interpolated has no known bounds, unless it is declared
//   mediump: by that the author promises that it is about as large as one and that half precision suffices.
// - Backward: how much does the color of the pixel move when this value moves? Coordinates, derivatives, equality and everything that
//   decides about discarding or coverage count as infinitely sensitive.
// An instruction becomes half where neither its operands nor its result can overflow and the rounding error, carried to the pixel, stays small.
//
// Returns an empty vector if there was nothing to do or the module contains something unexpected. It is safe to use the original then.
Vector<uint8_t> spirv_relax_to_half(const Vector<uint8_t> &p_spirv);
