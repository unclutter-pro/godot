/**************************************************************************/
/*  spirv_half.cpp                                                          */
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

#include "spirv_half.h"

#include "core/math/math_funcs.h"
#include "core/templates/local_vector.h"

#include "thirdparty/spirv-cross/GLSL.std.450.h"
#define SPV_ENABLE_UTILITY_CODE
#include "thirdparty/spirv-headers/include/spirv/unified1/spirv.h"

namespace SpirvHalf {

constexpr float INFINITE = 1e30f;
// The largest value that may be held in half precision. Leaves room for sums of what the analysis does not foresee.
constexpr float LARGEST = 2048.0f;
// What is cut off at such a value is a weight or a color.
constexpr float CAPPED = 4.0f;
// Below this constants turn into denormals or zero, and guards like max(x, 1e-9) would lose their meaning.
constexpr float SMALLEST = 6.2e-5f;
// How much of its own size a value may count for in the color. Half precision rounds by 1 / 2048 at most.
constexpr float TOLERANCE = 64.0f;
// Influence of a value that is compared with another one: the border between two cases may move a little, but not much.
constexpr float DECIDES = 8.0f;
// Influence of what decides how steep a step is, or how wide it is on the screen, where that isn't known.
constexpr float STEEP = 8.0f;
// How often a loop is followed before what still grows is taken for unbounded.
constexpr uint32_t ROUNDS = 3;

struct Range {
	float lo[4] = {};
	float hi[4] = {};
};

struct Influence {
	float s[4] = {};
};

struct Use {
	uint32_t id;
	uint32_t component;
	float s;
};

struct Instruction {
	uint32_t op = 0;
	uint32_t at = 0;
	uint32_t count = 0;
	uint32_t type = 0;
	uint32_t result = 0;
};

struct Type {
	uint32_t op = 0;
	uint32_t width = 0; // Of a float, or of the components of a vector of floats.
	uint32_t components = 0; // 1 for a float, 2 to 4 for a vector of floats, otherwise 0.
	uint32_t pointee = 0;
	uint32_t storage = 0;
};

struct Loop {
	uint32_t header = 0; // Instruction of the label it begins with, plus one.
	uint32_t merge = 0; // Label of the block after it.
	uint32_t rounds = 0;
};

struct Pointer {
	uint32_t variable = 0; // Index into variables plus one.
	int32_t component = -1; // -1: all of it, -2: not known which.
};

struct Function {
	uint32_t begin = 0;
	uint32_t end = 0;
	uint32_t id = 0;
	LocalVector<uint32_t> parameters;
};

float limit(float p_x) {
	return p_x > INFINITE ? INFINITE : (p_x < -INFINITE ? -INFINITE : p_x);
}

bool is_infinite(float p_x) {
	return p_x >= INFINITE || p_x <= -INFINITE;
}

// Zero times anything is zero here, however large the bounds are.
float times(float p_a, float p_b) {
	if (p_a == 0.0f || p_b == 0.0f) {
		return 0.0f;
	}
	if (is_infinite(p_a) || is_infinite(p_b)) {
		return (p_a < 0.0f) == (p_b < 0.0f) ? INFINITE : -INFINITE;
	}
	return limit(p_a * p_b);
}

float as_float(uint32_t p_bits) {
	union {
		uint32_t u;
		float f;
	} v;
	v.u = p_bits;
	return v.f;
}

class Relaxer {
	LocalVector<uint32_t> words;
	LocalVector<Instruction> code;
	LocalVector<Function> functions;
	LocalVector<Type> types;
	LocalVector<uint32_t> type_of; // Type of each id that has one.
	LocalVector<uint32_t> def; // Instruction that defines an id, plus one.
	LocalVector<uint32_t> function_of; // Index of the function an id names, plus one.
	LocalVector<bool> constant;
	LocalVector<bool> relaxed;
	LocalVector<bool> kills; // Blocks that end in a discard.
	LocalVector<Range> range; // What each id can be, over all calls.
	LocalVector<Range> now; // The same within the current call.
	LocalVector<bool> seen;
	LocalVector<Influence> influence;
	LocalVector<Influence> flow;
	LocalVector<Pointer> pointer;
	LocalVector<uint32_t> variables; // Ids of the variables that are followed: floats and vectors of floats within the invocation.
	LocalVector<bool> fixed_variable; // Has to stay as it is.
	LocalVector<Range> cells; // What each variable holds at the moment.
	LocalVector<Influence> loads; // How much the following instructions depend on what each variable holds at the moment.
	LocalVector<LocalVector<Range>> cells_at; // At the beginning of a block, by label.
	LocalVector<LocalVector<Influence>> loads_at;
	LocalVector<Loop> loop_at; // By the label of the header.
	LocalVector<uint32_t> merges; // Header of the loop that a label comes after.
	LocalVector<bool> half_id;
	LocalVector<bool> half_variable;
	LocalVector<Use> uses;
	uint32_t bound = 0;
	uint32_t glsl = 0;
	bool failed = false;

	uint32_t arg(const Instruction &p_i, uint32_t p_index) const { return p_index < p_i.count ? words[p_i.at + p_index] : 0; }
	uint32_t components(uint32_t p_id) const { return types[type_of[p_id]].components; }
	bool is_float(uint32_t p_id) const { return type_of[p_id] != 0 && components(p_id) > 0; }
	// How much the error of what this is multiplied with grows. In relation to the product it stays as large as it was to the factor, so only
	// constants count: what is known to amplify. Bounds of anything else are far wider than what it usually is, and would add up to nonsense.
	float factor(uint32_t p_id, uint32_t p_component) const { return constant[p_id] ? largest(p_id, p_component) : MIN(largest(p_id, p_component), 1.0f); }
	float largest(uint32_t p_id, uint32_t p_component) const { return MAX(Math::abs(range[p_id].lo[p_component]), Math::abs(range[p_id].hi[p_component])); }

	bool _parse(const uint32_t *p_words, uint32_t p_count);
	bool _is_same(uint32_t p_a, uint32_t p_b) const;
	float _normalizes(uint32_t p_vector, uint32_t p_scalar) const;
	Range _evaluate(const Instruction &p_i);
	Range _call(const Function &p_function);
	void _uses(const Instruction &p_i, const Influence &p_result);
	void _others(const Instruction &p_i, uint32_t p_from, float p_s);
	void _call_back(const Function &p_function, const Influence &p_result);
	bool _is_arithmetic(const Instruction &p_i) const;
	bool _is_move(const Instruction &p_i) const;
	bool _fits(const Instruction &p_i);
	bool _choose();
	Vector<uint8_t> _write();

public:
	Vector<uint8_t> relax(const Vector<uint8_t> &p_spirv);
};

bool Relaxer::_parse(const uint32_t *p_words, uint32_t p_count) {
	if (p_count < 5 || p_words[0] != SpvMagicNumber) {
		return false;
	}
	words.resize(p_count);
	memcpy(words.ptr(), p_words, p_count * sizeof(uint32_t));
	bound = words[3];

	types.resize_initialized(bound);
	type_of.resize_initialized(bound);
	def.resize_initialized(bound);
	function_of.resize_initialized(bound);
	constant.resize_initialized(bound);
	relaxed.resize_initialized(bound);
	kills.resize_initialized(bound);
	range.resize_initialized(bound);
	now.resize_initialized(bound);
	seen.resize_initialized(bound);
	influence.resize_initialized(bound);
	flow.resize_initialized(bound);
	pointer.resize_initialized(bound);
	cells_at.resize(bound);
	loads_at.resize(bound);
	loop_at.resize_initialized(bound);
	merges.resize_initialized(bound);
	half_id.resize_initialized(bound);

	uint32_t label = 0;
	for (uint32_t at = 5; at < p_count;) {
		Instruction i;
		i.op = words[at] & 0xFFFF;
		i.count = words[at] >> 16;
		i.at = at;
		if (i.count == 0 || at + i.count > p_count) {
			return false;
		}
		bool has_result = false;
		bool has_type = false;
		SpvHasResultAndType((SpvOp)i.op, &has_result, &has_type);
		i.type = has_type ? words[at + 1] : 0;
		i.result = has_result ? words[at + (has_type ? 2 : 1)] : 0;
		if (i.result >= bound || i.type >= bound) {
			return false;
		}
		at += i.count;
		if (i.result) {
			def[i.result] = code.size() + 1;
			type_of[i.result] = i.type;
		}

		Range &r = range[i.result];
		switch (i.op) {
			case SpvOpExtInstImport:
				if (strcmp((const char *)&words[i.at + 2], "GLSL.std.450") == 0) {
					glsl = i.result;
				}
				break;
			case SpvOpDecorate:
				if (arg(i, 2) == SpvDecorationRelaxedPrecision) {
					relaxed[arg(i, 1)] = true;
				}
				break;
			case SpvOpTypeFloat:
				types[i.result] = { i.op, arg(i, 2), 1, 0, 0 };
				break;
			case SpvOpTypeVector:
				types[i.result] = { i.op, types[arg(i, 2)].width, types[arg(i, 2)].op == SpvOpTypeFloat ? arg(i, 3) : 0, 0, 0 };
				break;
			case SpvOpTypePointer:
				types[i.result] = { i.op, 0, 0, arg(i, 3), arg(i, 2) };
				break;
			case SpvOpTypeVoid:
			case SpvOpTypeBool:
			case SpvOpTypeInt:
			case SpvOpTypeMatrix:
			case SpvOpTypeArray:
			case SpvOpTypeStruct:
				types[i.result].op = i.op;
				break;
			case SpvOpConstant:
				constant[i.result] = true;
				if (types[i.type].components == 1) {
					r.lo[0] = r.hi[0] = types[i.type].width == 16 ? Math::half_to_float(arg(i, 3)) : as_float(arg(i, 3));
				}
				break;
			case SpvOpConstantComposite:
				constant[i.result] = true;
				for (uint32_t c = 0; c < types[i.type].components; c++) {
					r.lo[c] = range[arg(i, 3 + c)].lo[0];
					r.hi[c] = range[arg(i, 3 + c)].hi[0];
				}
				break;
			case SpvOpConstantNull:
				constant[i.result] = true;
				break;
			case SpvOpFunction: {
				Function f;
				f.begin = code.size();
				f.id = i.result;
				functions.push_back(f);
				function_of[i.result] = functions.size();
			} break;
			case SpvOpFunctionParameter:
				functions[functions.size() - 1].parameters.push_back(i.result);
				break;
			case SpvOpFunctionEnd:
				functions[functions.size() - 1].end = code.size() + 1;
				break;
			case SpvOpLabel:
				label = i.result;
				break;
			case SpvOpLoopMerge:
				loop_at[label].header = def[label];
				loop_at[label].merge = arg(i, 1);
				merges[arg(i, 1)] = label;
				break;
			case SpvOpKill:
			case SpvOpTerminateInvocation:
			case SpvOpDemoteToHelperInvocation:
				kills[label] = true;
				break;
			case SpvOpVariable: {
				const Type &pointee = types[types[i.type].pointee];
				if ((arg(i, 3) == SpvStorageClassFunction || arg(i, 3) == SpvStorageClassPrivate || arg(i, 3) == SpvStorageClassOutput) && pointee.components > 0) {
					variables.push_back(i.result);
					fixed_variable.push_back(arg(i, 3) != SpvStorageClassFunction || pointee.width != 32 || i.count > 4);
					pointer[i.result].variable = variables.size();
				}
			} break;
			default:
				break;
		}
		code.push_back(i);
	}
	cells.resize_initialized(variables.size());
	loads.resize_initialized(variables.size());
	return glsl != 0 && !functions.is_empty();
}

// Whether two ids hold the same value: glslang loads a variable again for each use.
bool Relaxer::_is_same(uint32_t p_a, uint32_t p_b) const {
	if (p_a == p_b) {
		return true;
	}
	if (!def[p_a] || !def[p_b]) {
		return false;
	}
	const Instruction &a = code[def[p_a] - 1];
	const Instruction &b = code[def[p_b] - 1];
	if (a.op != SpvOpLoad || b.op != SpvOpLoad || arg(a, 3) != arg(b, 3)) {
		return false;
	}
	for (uint32_t k = MIN(def[p_a], def[p_b]); k < MAX(def[p_a], def[p_b]); k++) {
		if (code[k].op == SpvOpStore || code[k].op == SpvOpFunctionCall || code[k].op == SpvOpLabel) {
			return false;
		}
	}
	return true;
}

// If the vector times the scalar is a direction times a factor, as in v * (inversesqrt(max(dot(v, v), 1e-9)) * factor): the largest that factor can be.
float Relaxer::_normalizes(uint32_t p_vector, uint32_t p_scalar) const {
	float factor = 1.0f;
	Instruction i = def[p_scalar] ? code[def[p_scalar] - 1] : Instruction();
	if (i.op == SpvOpFMul) {
		factor = MAX(Math::abs(now[arg(i, 4)].lo[0]), Math::abs(now[arg(i, 4)].hi[0]));
		i = def[arg(i, 3)] ? code[def[arg(i, 3)] - 1] : Instruction();
	}
	if (i.op != SpvOpExtInst || arg(i, 3) != glsl || arg(i, 4) != GLSLstd450InverseSqrt || !def[arg(i, 5)]) {
		return INFINITE;
	}
	i = code[def[arg(i, 5)] - 1];
	if (i.op == SpvOpExtInst && arg(i, 3) == glsl && arg(i, 4) == GLSLstd450FMax && def[arg(i, 5)]) {
		i = code[def[arg(i, 5)] - 1];
	}
	return i.op == SpvOpDot && _is_same(arg(i, 3), arg(i, 4)) && _is_same(arg(i, 3), p_vector) ? factor : INFINITE;
}

Range Relaxer::_evaluate(const Instruction &p_i) {
	Range r;
	const uint32_t n = types[p_i.type].components;
	for (uint32_t c = 0; c < 4; c++) {
		r.lo[c] = -INFINITE;
		r.hi[c] = INFINITE;
	}
	auto all = [&](float p_lo, float p_hi) {
		for (uint32_t c = 0; c < n; c++) {
			r.lo[c] = p_lo;
			r.hi[c] = p_hi;
		}
	};
	auto product = [](float p_alo, float p_ahi, float p_blo, float p_bhi, float &r_lo, float &r_hi) {
		const float p[4] = { times(p_alo, p_blo), times(p_alo, p_bhi), times(p_ahi, p_blo), times(p_ahi, p_bhi) };
		r_lo = MIN(MIN(p[0], p[1]), MIN(p[2], p[3]));
		r_hi = MAX(MAX(p[0], p[1]), MAX(p[2], p[3]));
	};
	const Range &a = now[p_i.count > 3 ? MIN(arg(p_i, 3), bound - 1) : 0];
	const Range &b = now[p_i.count > 4 ? MIN(arg(p_i, 4), bound - 1) : 0];

	switch (p_i.op) {
		case SpvOpFNegate:
			for (uint32_t c = 0; c < n; c++) {
				r.lo[c] = -a.hi[c];
				r.hi[c] = -a.lo[c];
			}
			break;
		case SpvOpFAdd:
			for (uint32_t c = 0; c < n; c++) {
				r.lo[c] = limit(a.lo[c] + b.lo[c]);
				r.hi[c] = limit(a.hi[c] + b.hi[c]);
			}
			break;
		case SpvOpFSub:
			for (uint32_t c = 0; c < n; c++) {
				r.lo[c] = limit(a.lo[c] - b.hi[c]);
				r.hi[c] = limit(a.hi[c] - b.lo[c]);
			}
			break;
		case SpvOpFMul:
			for (uint32_t c = 0; c < n; c++) {
				product(a.lo[c], a.hi[c], b.lo[c], b.hi[c], r.lo[c], r.hi[c]);
				if (arg(p_i, 3) == arg(p_i, 4)) {
					r.lo[c] = MAX(r.lo[c], 0.0f);
				}
			}
			break;
		case SpvOpVectorTimesScalar:
			for (uint32_t c = 0; c < n; c++) {
				product(a.lo[c], a.hi[c], b.lo[0], b.hi[0], r.lo[c], r.hi[c]);
			}
			if (const float factor = _normalizes(arg(p_i, 3), arg(p_i, 4)); !is_infinite(factor)) {
				for (uint32_t c = 0; c < n; c++) {
					r.lo[c] = MAX(r.lo[c], -factor);
					r.hi[c] = MIN(r.hi[c], factor);
				}
			}
			break;
		case SpvOpMatrixTimesVector:
			// Three by three turn a direction from one space to another, all others are about places.
			if (n == 3 && components(arg(p_i, 4)) == 3) {
				float m = 0.0f;
				for (uint32_t c = 0; c < 3; c++) {
					m = MAX(m, MAX(Math::abs(b.lo[c]), Math::abs(b.hi[c])));
				}
				all(-times(m, 1.75f), times(m, 1.75f));
			}
			break;
		case SpvOpDot: {
			float lo = 0.0f;
			float hi = 0.0f;
			for (uint32_t c = 0; c < components(arg(p_i, 3)); c++) {
				float l, h;
				product(a.lo[c], a.hi[c], b.lo[c], b.hi[c], l, h);
				if (arg(p_i, 3) == arg(p_i, 4)) {
					l = MAX(l, 0.0f);
				}
				lo = limit(lo + l);
				hi = limit(hi + h);
			}
			all(lo, hi);
		} break;
		case SpvOpFDiv:
			for (uint32_t c = 0; c < n; c++) {
				if (b.lo[c] > 0.0f || b.hi[c] < 0.0f) {
					product(a.lo[c], a.hi[c], 1.0f / b.hi[c], 1.0f / b.lo[c], r.lo[c], r.hi[c]);
				}
			}
			break;
		case SpvOpFConvert:
		case SpvOpCopyObject:
			r = a;
			break;
		case SpvOpSelect: {
			const Range &d = now[arg(p_i, 5)];
			for (uint32_t c = 0; c < n; c++) {
				r.lo[c] = MIN(b.lo[c], d.lo[c]);
				r.hi[c] = MAX(b.hi[c], d.hi[c]);
			}
		} break;
		case SpvOpPhi:
			break;
		case SpvOpCompositeConstruct: {
			uint32_t c = 0;
			for (uint32_t k = 3; k < p_i.count && n > 0; k++) {
				const uint32_t part = arg(p_i, k);
				for (uint32_t j = 0; j < components(part) && c < n; j++, c++) {
					r.lo[c] = now[part].lo[j];
					r.hi[c] = now[part].hi[j];
				}
			}
		} break;
		case SpvOpCompositeExtract:
			if (n == 1 && p_i.count == 5 && components(arg(p_i, 3)) > 1) {
				all(a.lo[arg(p_i, 4) & 3], a.hi[arg(p_i, 4) & 3]);
			}
			break;
		case SpvOpCompositeInsert:
			if (n > 1 && p_i.count == 6) {
				r = b;
				r.lo[arg(p_i, 5) & 3] = a.lo[0];
				r.hi[arg(p_i, 5) & 3] = a.hi[0];
			}
			break;
		case SpvOpVectorShuffle: {
			const uint32_t first = components(arg(p_i, 3));
			for (uint32_t c = 0; c < n; c++) {
				const uint32_t from = arg(p_i, 5 + c);
				const Range &source = from < first ? a : b;
				if (from != 0xFFFFFFFF) {
					r.lo[c] = source.lo[(from < first ? from : from - first) & 3];
					r.hi[c] = source.hi[(from < first ? from : from - first) & 3];
				}
			}
		} break;
		case SpvOpImageSampleImplicitLod:
		case SpvOpImageSampleExplicitLod:
		case SpvOpImageSampleProjImplicitLod:
		case SpvOpImageSampleProjExplicitLod:
		case SpvOpImageGather:
			// Pictures hold colors. What is looked up with texelFetch() may be anything.
			all(-1.0f, 1.0f);
			break;
		case SpvOpImageSampleDrefImplicitLod:
		case SpvOpImageSampleDrefExplicitLod:
		case SpvOpImageSampleProjDrefImplicitLod:
		case SpvOpImageSampleProjDrefExplicitLod:
			all(0.0f, 1.0f);
			break;
		case SpvOpExtInst: {
			if (arg(p_i, 3) != glsl) {
				break;
			}
			const Range &x = now[p_i.count > 5 ? arg(p_i, 5) : 0];
			const Range &y = now[p_i.count > 6 ? arg(p_i, 6) : 0];
			const Range &z = now[p_i.count > 7 ? arg(p_i, 7) : 0];
			switch (arg(p_i, 4)) {
				case GLSLstd450FAbs:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = x.lo[c] <= 0.0f && x.hi[c] >= 0.0f ? 0.0f : MIN(Math::abs(x.lo[c]), Math::abs(x.hi[c]));
						r.hi[c] = MAX(Math::abs(x.lo[c]), Math::abs(x.hi[c]));
					}
					break;
				case GLSLstd450FSign:
				case GLSLstd450Sin:
				case GLSLstd450Cos:
				case GLSLstd450Normalize:
				case GLSLstd450UnpackHalf2x16:
					all(-1.0f, 1.0f);
					break;
				case GLSLstd450Fract:
				case GLSLstd450Step:
				case GLSLstd450SmoothStep:
					all(0.0f, 1.0f);
					break;
				case GLSLstd450Floor:
				case GLSLstd450Round:
				case GLSLstd450Trunc:
				case GLSLstd450Ceil:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = limit(x.lo[c] - 1.0f);
						r.hi[c] = limit(x.hi[c] + 1.0f);
					}
					break;
				case GLSLstd450FMin:
				case GLSLstd450NMin:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = MIN(x.lo[c], y.lo[c]);
						r.hi[c] = MIN(x.hi[c], y.hi[c]);
						if (is_infinite(r.lo[c]) && r.hi[c] >= 0.0f && r.hi[c] <= CAPPED) {
							r.lo[c] = -LARGEST; // Capped at the size of a color, so it isn't a place and won't be far below zero.
						}
					}
					break;
				case GLSLstd450FMax:
				case GLSLstd450NMax:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = MAX(x.lo[c], y.lo[c]);
						r.hi[c] = MAX(x.hi[c], y.hi[c]);
					}
					break;
				case GLSLstd450FClamp:
				case GLSLstd450NClamp:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = MIN(MAX(x.lo[c], y.lo[c]), z.hi[c]);
						r.hi[c] = MAX(MIN(x.hi[c], z.hi[c]), y.lo[c]);
					}
					break;
				case GLSLstd450FMix:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = MIN(x.lo[c], y.lo[c]);
						r.hi[c] = MAX(x.hi[c], y.hi[c]);
						if (z.lo[c] < 0.0f || z.hi[c] > 1.0f) {
							const float beyond = times(r.hi[c] - r.lo[c], MAX(-z.lo[c], z.hi[c] - 1.0f));
							r.lo[c] = limit(r.lo[c] - beyond);
							r.hi[c] = limit(r.hi[c] + beyond);
						}
					}
					break;
				case GLSLstd450Fma:
					for (uint32_t c = 0; c < n; c++) {
						product(x.lo[c], x.hi[c], y.lo[c], y.hi[c], r.lo[c], r.hi[c]);
						r.lo[c] = limit(r.lo[c] + z.lo[c]);
						r.hi[c] = limit(r.hi[c] + z.hi[c]);
					}
					break;
				case GLSLstd450Sqrt:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = Math::sqrt(MAX(x.lo[c], 0.0f));
						r.hi[c] = is_infinite(x.hi[c]) ? INFINITE : Math::sqrt(MAX(x.hi[c], 0.0f));
					}
					break;
				case GLSLstd450InverseSqrt:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = 0.0f;
						if (x.lo[c] > 0.0f) {
							r.hi[c] = 1.0f / Math::sqrt(x.lo[c]);
						}
					}
					break;
				case GLSLstd450Exp:
				case GLSLstd450Exp2:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = 0.0f;
						if (x.hi[c] < 20.0f) {
							r.hi[c] = arg(p_i, 4) == GLSLstd450Exp ? Math::exp(x.hi[c]) : Math::pow(2.0f, x.hi[c]);
						}
					}
					break;
				case GLSLstd450Pow:
					for (uint32_t c = 0; c < n; c++) {
						r.lo[c] = 0.0f;
						if (y.lo[c] >= 0.0f && y.hi[c] < 64.0f && x.hi[c] < 1000.0f) {
							r.hi[c] = limit(MAX(1.0f, Math::pow(MAX(x.hi[c], 1.0f), y.hi[c])));
						}
					}
					break;
				case GLSLstd450Length:
				case GLSLstd450Distance: {
					float square = 0.0f;
					for (uint32_t c = 0; c < components(arg(p_i, 5)); c++) {
						float d = MAX(Math::abs(x.lo[c]), Math::abs(x.hi[c]));
						if (arg(p_i, 4) == GLSLstd450Distance) {
							d = limit(d + MAX(Math::abs(y.lo[c]), Math::abs(y.hi[c])));
						}
						square = limit(square + times(d, d));
					}
					all(0.0f, is_infinite(square) ? INFINITE : Math::sqrt(square));
				} break;
				case GLSLstd450Cross:
				case GLSLstd450Reflect: {
					float m = 0.0f;
					float k = 0.0f;
					for (uint32_t c = 0; c < n; c++) {
						m = MAX(m, MAX(Math::abs(x.lo[c]), Math::abs(x.hi[c])));
						k = MAX(k, MAX(Math::abs(y.lo[c]), Math::abs(y.hi[c])));
					}
					const float e = arg(p_i, 4) == GLSLstd450Cross ? times(times(m, k), 2.0f) : limit(m + times(times(m, 2.0f * n), times(k, k)));
					all(-e, e);
				} break;
				default:
					break;
			}
		} break;
		default:
			break;
	}
	return r;
}

Range Relaxer::_call(const Function &p_function) {
	Range result;
	bool returned = false;
	LocalVector<Range> cells_after;
	auto join_range = [](Range &r_a, const Range &p_b) {
		for (uint32_t c = 0; c < 4; c++) {
			r_a.lo[c] = MIN(r_a.lo[c], p_b.lo[c]);
			r_a.hi[c] = MAX(r_a.hi[c], p_b.hi[c]);
		}
	};
	auto join_cells = [&](LocalVector<Range> &r_a) {
		if (r_a.is_empty()) {
			r_a = cells;
		} else {
			for (uint32_t v = 0; v < cells.size(); v++) {
				join_range(r_a[v], cells[v]);
			}
		}
	};
	auto keep = [&](uint32_t p_id) {
		if (seen[p_id]) {
			join_range(range[p_id], now[p_id]);
		} else {
			range[p_id] = now[p_id];
			seen[p_id] = true;
		}
	};

	for (uint32_t k = p_function.begin; k < p_function.end; k++) {
		if (code[k].op == SpvOpLabel) {
			cells_at[code[k].result].clear();
		}
	}
	for (uint32_t p : p_function.parameters) {
		if (is_float(p)) {
			keep(p);
		}
	}

	for (uint32_t k = p_function.begin; k < p_function.end; k++) {
		const Instruction i = code[k];
		switch (i.op) {
			case SpvOpLabel:
				if (loop_at[i.result].header) {
					loop_at[i.result].rounds = 0;
				}
				if (!cells_at[i.result].is_empty()) {
					cells = cells_at[i.result];
				}
				break;
			case SpvOpBranch: {
				const uint32_t target = arg(i, 1);
				if (def[target] - 1 > k) {
					join_cells(cells_at[target]);
					break;
				}
				// Back to the header of a loop. Go round until nothing changes, and give up on what keeps growing.
				LocalVector<Range> before;
				before = cells_at[target];
				join_cells(cells_at[target]);
				bool grown = false;
				loop_at[target].rounds++;
				for (uint32_t v = 0; v < variables.size(); v++) {
					for (uint32_t c = 0; c < 4; c++) {
						Range &r = cells_at[target][v];
						if (r.lo[c] < before[v].lo[c]) {
							grown = true;
							r.lo[c] = loop_at[target].rounds > ROUNDS ? -INFINITE : r.lo[c];
						}
						if (r.hi[c] > before[v].hi[c]) {
							grown = true;
							r.hi[c] = loop_at[target].rounds > ROUNDS ? INFINITE : r.hi[c];
						}
					}
				}
				if (grown) {
					cells = cells_at[target];
					k = def[target] - 1; // The loop goes on right after the label.
				}
			} break;
			case SpvOpBranchConditional:
				join_cells(cells_at[arg(i, 2)]);
				join_cells(cells_at[arg(i, 3)]);
				break;
			case SpvOpSwitch:
				join_cells(cells_at[arg(i, 2)]);
				for (uint32_t a = 4; a < i.count; a += 2) {
					join_cells(cells_at[arg(i, a)]);
				}
				break;
			case SpvOpReturn:
			case SpvOpReturnValue:
				if (i.op == SpvOpReturnValue) {
					if (returned) {
						join_range(result, now[arg(i, 1)]);
					} else {
						result = now[arg(i, 1)];
					}
				}
				returned = true;
				join_cells(cells_after);
				break;
			case SpvOpVariable:
				if (pointer[i.result].variable) {
					cells[pointer[i.result].variable - 1] = i.count > 4 ? range[arg(i, 4)] : Range();
				}
				break;
			case SpvOpAccessChain:
			case SpvOpInBoundsAccessChain: {
				const Pointer base = pointer[arg(i, 3)];
				pointer[i.result] = Pointer();
				if (base.variable && i.count == 5) {
					const Instruction &index = code[def[arg(i, 4)] - 1];
					pointer[i.result].variable = base.variable;
					pointer[i.result].component = index.op == SpvOpConstant ? int32_t(arg(index, 3) & 3) : -2;
				}
			} break;
			case SpvOpStore: {
				const Pointer p = pointer[arg(i, 1)];
				if (p.variable) {
					const Range &value = now[arg(i, 2)];
					Range &cell = cells[p.variable - 1];
					if (p.component == -1) {
						cell = value;
					} else {
						for (int32_t c = 0; c < 4; c++) {
							if (p.component == c) {
								cell.lo[c] = value.lo[0];
								cell.hi[c] = value.hi[0];
							} else if (p.component == -2) {
								cell.lo[c] = MIN(cell.lo[c], value.lo[0]);
								cell.hi[c] = MAX(cell.hi[c], value.hi[0]);
							}
						}
					}
				}
			} break;
			default:
				break;
		}

		if (!i.result || i.op == SpvOpFunction || i.op == SpvOpFunctionParameter) {
			continue;
		}
		if (i.op == SpvOpFunctionCall) {
			const uint32_t callee = function_of[arg(i, 3)];
			if (!callee) {
				failed = true;
				return result;
			}
			const Function &f = functions[callee - 1];
			for (uint32_t a = 0; a < f.parameters.size(); a++) {
				pointer[f.parameters[a]] = pointer[arg(i, 4 + a)];
				now[f.parameters[a]] = now[arg(i, 4 + a)];
				if (pointer[arg(i, 4 + a)].variable) {
					fixed_variable[pointer[arg(i, 4 + a)].variable - 1] = true;
				}
			}
			now[i.result] = _call(f);
		} else if (is_float(i.result)) {
			if (i.op == SpvOpLoad && pointer[arg(i, 3)].variable) {
				const Pointer p = pointer[arg(i, 3)];
				const Range cell = cells[p.variable - 1];
				if (p.component == -1) {
					now[i.result] = cell;
				} else {
					Range &r = now[i.result];
					r = Range();
					if (p.component >= 0) {
						r.lo[0] = cell.lo[p.component];
						r.hi[0] = cell.hi[p.component];
					} else {
						r.lo[0] = -INFINITE;
						r.hi[0] = INFINITE;
					}
				}
			} else if (!constant[i.result]) {
				now[i.result] = _evaluate(i);
			}
		} else {
			continue;
		}
		if (i.op == SpvOpCompositeExtract && relaxed[arg(i, 3)]) {
			relaxed[i.result] = true; // The precision of a matrix is that of its columns, too.
		}
		if (relaxed[i.result] || (is_float(i.result) && types[type_of[i.result]].width == 16)) {
			// The author vouches for it.
			for (uint32_t c = 0; c < components(i.result); c++) {
				if (is_infinite(now[i.result].lo[c]) || is_infinite(now[i.result].hi[c])) {
					now[i.result].lo[c] = -1.0f;
					now[i.result].hi[c] = 1.0f;
				}
			}
		}
		keep(i.result);
	}
	if (returned) {
		cells = cells_after;
	}
	return result;
}

// All ids of floats an unknown instruction could read. Literals may look like ids, that only errs on the safe side.
void Relaxer::_others(const Instruction &p_i, uint32_t p_from, float p_s) {
	for (uint32_t a = p_from; a < p_i.count; a++) {
		const uint32_t id = arg(p_i, a);
		if (id < bound && type_of[id] && def[id]) {
			const uint32_t n = MAX(components(id), 1u);
			for (uint32_t c = 0; c < n; c++) {
				uses.push_back({ id, c, p_s });
			}
		}
	}
}

// How much each operand influences the color, given how much the result does.
void Relaxer::_uses(const Instruction &p_i, const Influence &p_result) {
	uses.clear();
	const uint32_t n = p_i.type ? types[p_i.type].components : 0;
	const float *s = p_result.s;
	auto use = [&](uint32_t p_id, uint32_t p_component, float p_s) {
		uses.push_back({ p_id, p_component, p_s });
	};
	const uint32_t a = arg(p_i, 3);
	const uint32_t b = arg(p_i, 4);
	float any = 0.0f;
	for (uint32_t c = 0; c < 4; c++) {
		any = MAX(any, s[c]);
	}

	switch (p_i.op) {
		case SpvOpFNegate:
		case SpvOpFConvert:
		case SpvOpCopyObject:
			if (n == 0) {
				_others(p_i, 3, INFINITE);
				break;
			}
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, s[c]);
			}
			break;
		case SpvOpFAdd:
		case SpvOpFSub:
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, s[c]);
				use(b, c, s[c]);
			}
			break;
		case SpvOpFMul:
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, times(s[c], factor(b, c)));
				use(b, c, times(s[c], factor(a, c)));
			}
			break;
		case SpvOpVectorTimesScalar:
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, times(s[c], factor(b, 0)));
				use(b, 0, times(s[c], factor(a, c)));
			}
			break;
		case SpvOpDPdx:
		case SpvOpDPdy:
		case SpvOpFwidth:
		case SpvOpDPdxCoarse:
		case SpvOpDPdyCoarse:
		case SpvOpFwidthCoarse:
		case SpvOpDPdxFine:
		case SpvOpDPdyFine:
		case SpvOpFwidthFine:
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, times(s[c], STEEP));
			}
			break;
		case SpvOpMatrixTimesVector:
			for (uint32_t c = 0; c < components(b); c++) {
				use(b, c, components(b) == 3 && n == 3 ? times(any, 2.0f) : INFINITE);
			}
			use(a, 0, components(b) == 3 && n == 3 ? times(any, factor(b, 0)) : INFINITE);
			break;
		case SpvOpDot:
			for (uint32_t c = 0; c < components(a); c++) {
				use(a, c, times(s[0], factor(b, c)));
				use(b, c, times(s[0], factor(a, c)));
			}
			break;
		case SpvOpFDiv:
			for (uint32_t c = 0; c < n; c++) {
				use(a, c, constant[b] ? times(s[c], limit(1.0f / MAX(largest(b, c), 1e-20f))) : s[c]);
				use(b, c, s[c]);
			}
			break;
		case SpvOpSelect:
			for (uint32_t c = 0; c < n; c++) {
				use(b, c, s[c]);
				use(arg(p_i, 5), c, s[c]);
			}
			_others({ p_i.op, p_i.at, 4, p_i.type, p_i.result }, 3, n > 0 ? (any > 0.0f ? DECIDES : 0.0f) : (any > 0.0f ? INFINITE : 0.0f));
			break;
		case SpvOpPhi:
			for (uint32_t k = 3; k < p_i.count; k += 2) {
				for (uint32_t c = 0; c < MAX(n, 1u); c++) {
					use(arg(p_i, k), c, s[c]);
				}
			}
			break;
		case SpvOpCompositeConstruct: {
			if (n == 0) {
				_others(p_i, 3, types[p_i.type].op == SpvOpTypeStruct || types[p_i.type].op == SpvOpTypeArray ? INFINITE : any);
				break;
			}
			uint32_t c = 0;
			for (uint32_t k = 3; k < p_i.count; k++) {
				for (uint32_t j = 0; j < components(arg(p_i, k)) && c < n; j++, c++) {
					use(arg(p_i, k), j, s[c]);
				}
			}
		} break;
		case SpvOpCompositeExtract:
			if (n == 1 && p_i.count == 5 && components(a) > 1) {
				use(a, b & 3, s[0]);
			}
			// Everything else comes from matrices and structs, which are never touched.
			break;
		case SpvOpCompositeInsert:
			if (n > 1 && p_i.count == 6) {
				for (uint32_t c = 0; c < n; c++) {
					if (c == (arg(p_i, 5) & 3)) {
						use(a, 0, s[c]);
					} else {
						use(b, c, s[c]);
					}
				}
			} else {
				_others(p_i, 3, INFINITE);
			}
			break;
		case SpvOpVectorShuffle:
			for (uint32_t c = 0; c < n; c++) {
				const uint32_t from = arg(p_i, 5 + c);
				if (from != 0xFFFFFFFF) {
					const uint32_t first = components(a);
					use(from < first ? a : b, (from < first ? from : from - first) & 3, s[c]);
				}
			}
			break;
		case SpvOpFOrdLessThan:
		case SpvOpFOrdGreaterThan:
		case SpvOpFOrdLessThanEqual:
		case SpvOpFOrdGreaterThanEqual:
		case SpvOpFUnordLessThan:
		case SpvOpFUnordGreaterThan:
		case SpvOpFUnordLessThanEqual:
		case SpvOpFUnordGreaterThanEqual:
			// Of a vector the influence of all components is taken together.
			_others(p_i, 3, any);
			break;
		case SpvOpLogicalAnd:
		case SpvOpLogicalOr:
		case SpvOpLogicalNot:
		case SpvOpLogicalEqual:
		case SpvOpLogicalNotEqual:
		case SpvOpAny:
		case SpvOpAll:
			_others(p_i, 3, any);
			break;
		case SpvOpBranchConditional:
			use(arg(p_i, 1), 0, kills[arg(p_i, 2)] || kills[arg(p_i, 3)] ? INFINITE : DECIDES);
			break;
		case SpvOpLoad:
		case SpvOpFunctionCall:
		case SpvOpStore:
		case SpvOpReturnValue:
		case SpvOpAccessChain:
		case SpvOpInBoundsAccessChain:
		case SpvOpVariable:
			// These are followed where the blocks are.
			break;
		case SpvOpExtInst: {
			if (arg(p_i, 3) != glsl) {
				_others(p_i, 5, INFINITE);
				break;
			}
			const uint32_t x = arg(p_i, 5);
			const uint32_t y = arg(p_i, 6);
			const uint32_t z = arg(p_i, 7);
			switch (arg(p_i, 4)) {
				case GLSLstd450FAbs:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, s[c]);
					}
					break;
				case GLSLstd450FMin:
				case GLSLstd450FMax:
				case GLSLstd450NMin:
				case GLSLstd450NMax:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, s[c]);
						use(y, c, s[c]);
					}
					break;
				case GLSLstd450FClamp:
				case GLSLstd450NClamp:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, s[c]);
						use(y, c, s[c]);
						use(z, c, s[c]);
					}
					break;
				case GLSLstd450FMix:
					for (uint32_t c = 0; c < n; c++) {
						const float apart = limit(MAX(Math::abs(range[y].hi[c] - range[x].lo[c]), Math::abs(range[x].hi[c] - range[y].lo[c])));
						use(x, c, s[c]);
						use(y, c, s[c]);
						use(z, c, times(s[c], MIN(apart, 1.0f)));
					}
					break;
				case GLSLstd450Fma:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(s[c], factor(y, c)));
						use(y, c, times(s[c], factor(x, c)));
						use(z, c, s[c]);
					}
					break;
				case GLSLstd450SmoothStep:
					for (uint32_t c = 0; c < n; c++) {
						const float up = range[y].lo[c] - range[x].hi[c];
						const float down = range[x].lo[c] - range[y].hi[c];
						const float width = MAX(up, down);
						const float steep = width > 0.0f && !is_infinite(width) ? times(s[c], 1.5f / width) : times(s[c], STEEP);
						use(x, c, steep);
						use(y, c, steep);
						use(z, c, steep);
					}
					break;
				case GLSLstd450Step:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(s[c], DECIDES));
						use(y, c, times(s[c], DECIDES));
					}
					break;
				case GLSLstd450Sqrt:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(s[c], 0.5f / Math::sqrt(MAX(range[x].lo[c], 1e-4f))));
					}
					break;
				case GLSLstd450Exp2:
				case GLSLstd450Exp:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(s[c], range[p_i.result].hi[c]));
					}
					break;
				case GLSLstd450Sin:
				case GLSLstd450Cos:
					for (uint32_t c = 0; c < n; c++) {
						// Of a large angle the rounding is large, however small the sine is.
						use(x, c, times(s[c], MAX(largest(x, c), 1.0f)));
					}
					break;
				case GLSLstd450Pow:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, constant[y] ? times(s[c], largest(y, c)) : s[c]);
						use(y, c, s[c]);
					}
					break;
				case GLSLstd450Length:
					for (uint32_t c = 0; c < components(x); c++) {
						use(x, c, s[0]);
					}
					break;
				case GLSLstd450InverseSqrt:
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(s[c], range[x].lo[c] >= SMALLEST ? 1.0f : INFINITE));
					}
					break;
				case GLSLstd450Normalize:
					// What is so short that this is not enough points anywhere.
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(any, 4.0f));
					}
					break;
				case GLSLstd450Cross:
				case GLSLstd450Reflect: {
					float m = 0.0f;
					float k = 0.0f;
					for (uint32_t c = 0; c < n; c++) {
						m = MAX(m, factor(x, c));
						k = MAX(k, factor(y, c));
					}
					const bool cross = arg(p_i, 4) == GLSLstd450Cross;
					for (uint32_t c = 0; c < n; c++) {
						use(x, c, times(any, cross ? times(2.0f, k) : limit(1.0f + times(6.0f, times(k, k)))));
						use(y, c, times(any, cross ? times(2.0f, m) : times(12.0f, times(m, k))));
					}
				} break;
				case GLSLstd450PackHalf2x16:
					// It gets half precision anyway.
					use(x, 0, 1.0f);
					use(x, 1, 1.0f);
					break;
				default:
					_others(p_i, 5, INFINITE);
					break;
			}
		} break;
		default:
			// Among others: coordinates of pictures, derivatives, comparisons for equality, conversions to integers, writes to images.
			_others(p_i, p_i.result ? 3 : 1, INFINITE);
			break;
	}
}

void Relaxer::_call_back(const Function &p_function, const Influence &p_result) {
	LocalVector<Influence> loads_after;
	loads_after = loads;
	LocalVector<LocalVector<Influence>> flow_after; // Of the loops around, innermost last.
	auto add = [&](uint32_t p_id, uint32_t p_component, float p_s) {
		float &f = flow[p_id].s[p_component & 3];
		f = MAX(f, p_s);
	};
	auto join_loads = [&](uint32_t p_label) {
		const LocalVector<Influence> &from = loads_at[p_label];
		for (uint32_t v = 0; v < from.size(); v++) {
			for (uint32_t c = 0; c < 4; c++) {
				loads[v].s[c] = MAX(loads[v].s[c], from[v].s[c]);
			}
		}
	};
	auto no_loads = [&]() {
		for (Influence &l : loads) {
			l = Influence();
		}
	};

	for (uint32_t k = p_function.begin; k < p_function.end; k++) {
		if (code[k].result) {
			flow[code[k].result] = Influence();
		}
		if (code[k].op == SpvOpLabel) {
			loads_at[code[k].result].clear();
		}
	}
	// Pointers were left as the last call set them, so they are followed once more.
	for (uint32_t k = p_function.begin; k < p_function.end; k++) {
		const Instruction &i = code[k];
		if ((i.op == SpvOpAccessChain || i.op == SpvOpInBoundsAccessChain) && i.count == 5) {
			pointer[i.result].variable = pointer[arg(i, 3)].variable;
		}
	}

	for (uint32_t k = p_function.end; k-- > p_function.begin;) {
		const Instruction i = code[k];
		switch (i.op) {
			case SpvOpBranch:
				no_loads();
				join_loads(arg(i, 1));
				break;
			case SpvOpBranchConditional:
				no_loads();
				join_loads(arg(i, 2));
				join_loads(arg(i, 3));
				break;
			case SpvOpSwitch:
				no_loads();
				join_loads(arg(i, 2));
				for (uint32_t a = 4; a < i.count; a += 2) {
					join_loads(arg(i, a));
				}
				break;
			case SpvOpKill:
			case SpvOpTerminateInvocation:
			case SpvOpUnreachable:
				no_loads();
				break;
			case SpvOpReturn:
			case SpvOpReturnValue:
				loads = loads_after;
				if (i.op == SpvOpReturnValue) {
					for (uint32_t c = 0; c < 4; c++) {
						add(arg(i, 1), c, is_float(arg(i, 1)) ? p_result.s[c] : INFINITE);
					}
				}
				break;
			case SpvOpLabel: {
				Loop &loop = loop_at[i.result];
				if (loop.header) {
					// What the next round reads was written in this one. Go round until nothing changes.
					LocalVector<Influence> &before = loads_at[i.result];
					bool grown = false;
					before.resize_initialized(variables.size());
					for (uint32_t v = 0; v < variables.size(); v++) {
						for (uint32_t c = 0; c < 4; c++) {
							// What grows further with each round is some weight that is not known, no loop here gets that far.
							if (loads[v].s[c] > before[v].s[c] * 1.001f && (loop.rounds < ROUNDS || is_infinite(loads[v].s[c]))) {
								grown = true;
								before[v].s[c] = loads[v].s[c];
							}
						}
					}
					loop.rounds++;
					if (grown) {
						flow = flow_after[flow_after.size() - 1];
						k = def[loop.merge] - 1;
						break;
					}
					loads = before;
					flow_after.remove_at(flow_after.size() - 1);
				} else {
					loads_at[i.result] = loads;
				}
				if (merges[i.result]) {
					loop_at[merges[i.result]].rounds = 0;
					loads_at[merges[i.result]].clear();
					flow_after.push_back(LocalVector<Influence>());
					flow_after[flow_after.size() - 1] = flow;
				}
			} break;
			case SpvOpStore: {
				const Pointer p = pointer[arg(i, 1)];
				const uint32_t value = arg(i, 2);
				if (p.variable) {
					Influence &l = loads[p.variable - 1];
					if (p.component == -1) {
						for (uint32_t c = 0; c < 4; c++) {
							add(value, c, l.s[c]);
							l.s[c] = 0.0f;
						}
					} else if (p.component >= 0) {
						add(value, 0, l.s[p.component]);
						l.s[p.component] = 0.0f;
					} else {
						add(value, 0, INFINITE);
					}
				} else {
					for (uint32_t c = 0; c < 4; c++) {
						add(value, c, INFINITE);
					}
				}
			} break;
			case SpvOpLoad: {
				const Pointer p = pointer[arg(i, 3)];
				if (p.variable && is_float(i.result)) {
					Influence &l = loads[p.variable - 1];
					for (uint32_t c = 0; c < 4; c++) {
						if (p.component == -1) {
							l.s[c] = MAX(l.s[c], flow[i.result].s[c]);
						} else if (p.component == int32_t(c) || p.component == -2) {
							l.s[c] = MAX(l.s[c], flow[i.result].s[0]);
						}
					}
				}
			} break;
			case SpvOpFunctionCall: {
				const Function &f = functions[function_of[arg(i, 3)] - 1];
				for (uint32_t a = 0; a < f.parameters.size(); a++) {
					pointer[f.parameters[a]] = pointer[arg(i, 4 + a)];
				}
				_call_back(f, flow[i.result]);
				for (uint32_t a = 0; a < f.parameters.size(); a++) {
					for (uint32_t c = 0; c < 4; c++) {
						add(arg(i, 4 + a), c, is_float(arg(i, 4 + a)) ? flow[f.parameters[a]].s[c] : INFINITE);
					}
				}
			} break;
			default: {
				Influence result;
				if (i.result) {
					result = flow[i.result];
				}
				_uses(i, result);
				for (const Use &u : uses) {
					add(u.id, u.component, u.s);
				}
			} break;
		}
		if (i.result) {
			for (uint32_t c = 0; c < 4; c++) {
				influence[i.result].s[c] = MAX(influence[i.result].s[c], flow[i.result].s[c]);
			}
		}
	}
}

bool Relaxer::_is_arithmetic(const Instruction &p_i) const {
	switch (p_i.op) {
		case SpvOpFNegate:
		case SpvOpFAdd:
		case SpvOpFSub:
		case SpvOpFMul:
		case SpvOpFDiv:
		case SpvOpVectorTimesScalar:
		case SpvOpDot:
			return true;
		case SpvOpExtInst:
			if (arg(p_i, 3) != glsl) {
				return false;
			}
			switch (arg(p_i, 4)) {
				case GLSLstd450FAbs:
				case GLSLstd450FMin:
				case GLSLstd450FMax:
				case GLSLstd450FClamp:
				case GLSLstd450NMin:
				case GLSLstd450NMax:
				case GLSLstd450NClamp:
				case GLSLstd450FMix:
				case GLSLstd450SmoothStep:
				case GLSLstd450Step:
				case GLSLstd450Fma:
				case GLSLstd450Sqrt:
				case GLSLstd450Cross:
				case GLSLstd450Reflect:
					return true;
				default:
					return false;
			}
		default:
			return false;
	}
}

bool Relaxer::_is_move(const Instruction &p_i) const {
	switch (p_i.op) {
		case SpvOpSelect:
		case SpvOpCompositeConstruct:
		case SpvOpCompositeExtract:
		case SpvOpCompositeInsert:
		case SpvOpVectorShuffle:
		case SpvOpCopyObject:
		case SpvOpFConvert:
			return true;
		default:
			return false;
	}
}

// Whether this instruction can be done in half precision, whatever its operands are.
bool Relaxer::_fits(const Instruction &p_i) {
	const uint32_t id = p_i.result;
	auto tolerable = [&](uint32_t p_id, uint32_t p_component, float p_s) {
		const float size = largest(p_id, p_component);
		return p_s == 0.0f || (size <= LARGEST && !is_infinite(p_s) && (relaxed[id] || times(factor(p_id, p_component), p_s) <= TOLERANCE));
	};
	for (uint32_t c = 0; c < components(id); c++) {
		if (!tolerable(id, c, influence[id].s[c])) {
			return false;
		}
	}
	_uses(p_i, influence[id]);
	for (const Use &u : uses) {
		if (!is_float(u.id)) {
			continue;
		}
		if (!tolerable(u.id, u.component, u.s)) {
			return false;
		}
		if (constant[u.id]) {
			const float size = largest(u.id, u.component);
			if (size != 0.0f && size < SMALLEST) {
				return false;
			}
		}
	}
	if (p_i.op == SpvOpFDiv) {
		for (uint32_t c = 0; c < components(id); c++) {
			const Range &b = range[arg(p_i, 4)];
			if (b.lo[c] < 1.0f / 256.0f && b.hi[c] > -1.0f / 256.0f) {
				return false;
			}
		}
	}
	if (p_i.op == SpvOpExtInst && arg(p_i, 4) == GLSLstd450Sqrt) {
		for (uint32_t c = 0; c < components(id); c++) {
			if (range[arg(p_i, 5)].lo[c] < 0.0f) {
				return false;
			}
		}
	}
	return true;
}

bool Relaxer::_choose() {
	half_variable.resize_initialized(variables.size());
	for (uint32_t v = 0; v < variables.size(); v++) {
		half_variable[v] = !fixed_variable[v];
	}
	LocalVector<bool> gains;
	bool any = false;
	// First all variables count that could be half. Those where nothing half is ever put into are dropped after each round.
	for (bool again = true; again;) {
		again = false;
		any = false;
		gains.clear();
		gains.resize_initialized(variables.size());
		for (const Function &f : functions) {
			for (uint32_t k = f.begin; k < f.end; k++) {
				const Instruction &i = code[k];
				if (i.op == SpvOpStore && pointer[arg(i, 1)].variable && half_id[arg(i, 2)]) {
					gains[pointer[arg(i, 1)].variable - 1] = true;
				}
				if (!i.result || !is_float(i.result) || types[type_of[i.result]].width != 32 || !seen[i.result]) {
					continue;
				}
				bool half = false;
				if (i.op == SpvOpLoad) {
					const uint32_t v = pointer[arg(i, 3)].variable;
					half = v && half_variable[v - 1];
					if (half && !again) {
						for (uint32_t c = 0; c < components(i.result); c++) {
							const float s = influence[i.result].s[c];
							if (s > 0.0f && (largest(i.result, c) > LARGEST || is_infinite(s) || (!relaxed[i.result] && times(factor(i.result, c), s) > TOLERANCE))) {
								half_variable[v - 1] = false;
								again = true;
							}
						}
					}
				} else if (_is_arithmetic(i)) {
					half = _fits(i);
				} else if (_is_move(i) && _fits(i)) {
					// Only along with what it moves.
					half = true;
					for (uint32_t a = i.op == SpvOpSelect ? 4 : 3; a < (i.op == SpvOpVectorShuffle ? 5 : (i.op == SpvOpCompositeExtract ? 4 : (i.op == SpvOpCompositeInsert ? 5 : i.count))); a++) {
						const uint32_t from = arg(i, a);
						half = half && is_float(from) && (constant[from] || half_id[from] || types[type_of[from]].width == 16);
					}
				}
				half_id[i.result] = half;
				any = any || half;
			}
		}
		for (uint32_t v = 0; v < variables.size() && !again; v++) {
			if (half_variable[v] && !gains[v]) {
				half_variable[v] = false;
				again = true;
			}
		}
	}
	return any;
}

Vector<uint8_t> Relaxer::_write() {
	uint32_t next = bound;
	LocalVector<uint32_t> half_type; // By number of components.
	half_type.resize_initialized(5);
	LocalVector<uint32_t> full_type;
	full_type.resize_initialized(5);
	LocalVector<uint32_t> half_pointer;
	half_pointer.resize_initialized(5);
	LocalVector<uint32_t> twin; // The same value in the other precision.
	twin.resize_initialized(bound);
	LocalVector<bool> wanted;
	wanted.resize_initialized(bound);
	bool has_capability = false;
	uint32_t first_function = functions[0].begin;

	for (uint32_t k = 0; k < first_function; k++) {
		const Instruction &i = code[k];
		has_capability = has_capability || (i.op == SpvOpCapability && arg(i, 1) == SpvCapabilityFloat16);
		if ((i.op == SpvOpTypeFloat || i.op == SpvOpTypeVector) && types[i.result].components) {
			(types[i.result].width == 16 ? half_type : full_type)[types[i.result].components] = i.result;
		}
	}
	for (uint32_t k = 0; k < first_function; k++) {
		const Type &t = types[code[k].result];
		if (code[k].op == SpvOpTypePointer && t.storage == SpvStorageClassFunction && types[t.pointee].width == 16 && types[t.pointee].components) {
			half_pointer[types[t.pointee].components] = code[k].result;
		}
	}

	auto is_half = [&](uint32_t p_id) { return half_id[p_id] || types[type_of[p_id]].width == 16; };
	// Position of the operands that are floats.
	auto operands = [&](const Instruction &p_i, uint32_t &r_from, uint32_t &r_to) {
		r_from = p_i.op == SpvOpExtInst ? 5 : (p_i.op == SpvOpSelect ? 4 : 3);
		r_to = p_i.op == SpvOpVectorShuffle || p_i.op == SpvOpCompositeInsert ? 5 : (p_i.op == SpvOpCompositeExtract ? 4 : p_i.count);
	};
	auto operand_ids = [&](const Instruction &p_i, uint32_t p_at) {
		// Which words of an instruction that stays as it is are ids of floats that turned half.
		const uint32_t id = arg(p_i, p_at);
		if (id >= bound || !half_id[id]) {
			return false;
		}
		switch (p_i.op) {
			case SpvOpFunctionCall:
			case SpvOpCompositeConstruct:
			case SpvOpPhi:
				return p_at >= 3;
			case SpvOpReturnValue:
				return p_at == 1;
			case SpvOpStore:
				return p_at == 2;
			case SpvOpExtInst:
				return p_at >= 5;
			case SpvOpVectorShuffle:
			case SpvOpCompositeInsert:
				return p_at == 3 || p_at == 4;
			case SpvOpCompositeExtract:
				return p_at == 3;
			case SpvOpImageSampleImplicitLod:
			case SpvOpImageSampleExplicitLod:
			case SpvOpImageSampleProjImplicitLod:
			case SpvOpImageSampleProjExplicitLod:
			case SpvOpImageFetch:
			case SpvOpImageRead:
				return p_at == 4 || p_at >= 6;
			case SpvOpImageSampleDrefImplicitLod:
			case SpvOpImageSampleDrefExplicitLod:
			case SpvOpImageSampleProjDrefImplicitLod:
			case SpvOpImageSampleProjDrefExplicitLod:
			case SpvOpImageGather:
			case SpvOpImageDrefGather:
				return p_at == 4 || p_at == 5 || p_at >= 7;
			case SpvOpImageWrite:
				return p_at == 2 || p_at == 3;
			case SpvOpBranchConditional:
			case SpvOpSwitch:
			case SpvOpLabel:
			case SpvOpLoopMerge:
			case SpvOpSelectionMerge:
			case SpvOpLoad:
			case SpvOpAccessChain:
			case SpvOpInBoundsAccessChain:
			case SpvOpVariable:
			case SpvOpBranch:
			case SpvOpLine:
				return false;
			default:
				return p_at >= (p_i.result ? 3u : 1u);
		}
	};

	// Who needs which value in the other precision?
	for (uint32_t k = first_function; k < code.size(); k++) {
		const Instruction &i = code[k];
		if (i.op == SpvOpLoad) {
			continue;
		}
		if (i.op == SpvOpStore) {
			const uint32_t v = pointer[arg(i, 1)].variable;
			const bool to_half = v && half_variable[v - 1];
			const uint32_t value = arg(i, 2);
			if (to_half ? !is_half(value) : half_id[value]) {
				wanted[value] = true;
			}
		} else if (i.result && half_id[i.result]) {
			uint32_t from, to;
			operands(i, from, to);
			for (uint32_t a = from; a < to; a++) {
				if (!is_half(arg(i, a))) {
					wanted[arg(i, a)] = true;
				}
			}
		} else if (i.op != SpvOpFConvert) {
			for (uint32_t a = 1; a < i.count; a++) {
				if (operand_ids(i, a)) {
					wanted[arg(i, a)] = true;
				}
			}
		}
	}
	for (uint32_t id = 1; id < bound; id++) {
		if (wanted[id]) {
			twin[id] = next++;
		}
	}

	LocalVector<uint32_t> out;
	out.reserve(words.size() * 5 / 4);
	for (uint32_t w = 0; w < 5; w++) {
		out.push_back(words[w]);
	}
	auto emit = [&](uint32_t p_op, std::initializer_list<uint32_t> p_words) {
		out.push_back(uint32_t(p_words.size() + 1) << 16 | p_op);
		for (uint32_t w : p_words) {
			out.push_back(w);
		}
	};
	auto new_types = [&]() {
		if (!half_type[1]) {
			half_type[1] = next++;
			emit(SpvOpTypeFloat, { half_type[1], 16 });
		}
		for (uint32_t n = 2; n <= 4; n++) {
			if (!half_type[n]) {
				half_type[n] = next++;
				emit(SpvOpTypeVector, { half_type[n], half_type[1], n });
			}
		}
		for (uint32_t n = 1; n <= 4; n++) {
			if (!half_pointer[n]) {
				half_pointer[n] = next++;
				emit(SpvOpTypePointer, { half_pointer[n], SpvStorageClassFunction, half_type[n] });
			}
		}
		// Constants get a twin of their own instead of a conversion.
		LocalVector<uint32_t> scalar;
		scalar.resize_initialized(bound);
		for (uint32_t k = 0; k < first_function; k++) {
			const Instruction &i = code[k];
			if (!i.result || !constant[i.result] || !twin[i.result]) {
				continue;
			}
			const uint32_t n = components(i.result);
			if (i.op == SpvOpConstantNull) {
				emit(SpvOpConstantNull, { half_type[n], twin[i.result] });
			} else if (n == 1) {
				emit(SpvOpConstant, { half_type[1], twin[i.result], Math::make_half_float(range[i.result].lo[0]) });
			} else {
				uint32_t part[4] = {};
				for (uint32_t c = 0; c < n; c++) {
					const uint32_t from = arg(i, 3 + c);
					if (code[def[from] - 1].op != SpvOpConstantNull && twin[from]) {
						// May be defined further down only if it stood there in the original, too.
						part[c] = twin[from];
					} else {
						if (!scalar[from]) {
							scalar[from] = next++;
							emit(SpvOpConstant, { half_type[1], scalar[from], Math::make_half_float(range[from].lo[0]) });
						}
						part[c] = scalar[from];
					}
				}
				out.push_back((n + 3) << 16 | SpvOpConstantComposite);
				out.push_back(half_type[n]);
				out.push_back(twin[i.result]);
				for (uint32_t c = 0; c < n; c++) {
					out.push_back(part[c]);
				}
			}
		}
	};

	LocalVector<uint32_t> pending;
	auto convert = [&](uint32_t p_id) {
		const uint32_t n = components(p_id);
		emit(SpvOpFConvert, { half_id[p_id] ? full_type[n] : half_type[n], twin[p_id], p_id });
	};

	for (uint32_t k = 0; k < code.size(); k++) {
		const Instruction &i = code[k];
		if (k == first_function) {
			new_types();
		}
		if (i.op == SpvOpDecorate && arg(i, 2) == SpvDecorationRelaxedPrecision) {
			continue;
		}
		if (i.op == SpvOpMemoryModel || (i.op == SpvOpExtension && !has_capability) || (i.op == SpvOpExtInstImport && !has_capability)) {
			if (!has_capability) {
				emit(SpvOpCapability, { SpvCapabilityFloat16 });
				has_capability = true;
			}
		}
		const bool in_front = i.op == SpvOpLabel || i.op == SpvOpVariable || i.op == SpvOpPhi || i.op == SpvOpFunctionParameter || i.op == SpvOpLine || i.op == SpvOpNoLine;
		if (!in_front && k > first_function) {
			for (uint32_t id : pending) {
				convert(id);
			}
			pending.clear();
		}

		const uint32_t start = out.size();
		for (uint32_t w = 0; w < i.count; w++) {
			out.push_back(words[i.at + w]);
		}
		if (k < first_function) {
			continue;
		}
		uint32_t *w = &out[start];
		if (i.op == SpvOpVariable) {
			const uint32_t v = pointer[i.result].variable;
			if (v && half_variable[v - 1]) {
				w[1] = half_pointer[types[types[i.type].pointee].components];
			}
		} else if (i.op == SpvOpAccessChain || i.op == SpvOpInBoundsAccessChain) {
			const uint32_t v = pointer[i.result].variable;
			if (v && half_variable[v - 1]) {
				w[1] = half_pointer[1];
			}
		} else if (i.op == SpvOpLoad) {
			if (half_id[i.result]) {
				w[1] = half_type[components(i.result)];
			}
		} else if (i.op == SpvOpStore) {
			const uint32_t v = pointer[arg(i, 1)].variable;
			const uint32_t value = arg(i, 2);
			if (v && half_variable[v - 1] ? !is_half(value) : half_id[value]) {
				w[2] = twin[value];
			}
		} else if (i.result && half_id[i.result]) {
			w[1] = half_type[components(i.result)];
			uint32_t from, to;
			operands(i, from, to);
			for (uint32_t a = from; a < to; a++) {
				if (!is_half(arg(i, a))) {
					w[a] = twin[arg(i, a)];
				}
			}
			if (i.op == SpvOpFConvert) {
				w[0] = (w[0] & 0xFFFF0000) | SpvOpCopyObject;
			}
		} else if (i.op == SpvOpFConvert) {
			if (half_id[arg(i, 3)] && types[i.type].width == 16) {
				w[0] = (w[0] & 0xFFFF0000) | SpvOpCopyObject;
			}
		} else {
			for (uint32_t a = 1; a < i.count; a++) {
				if (operand_ids(i, a)) {
					w[a] = twin[arg(i, a)];
				}
			}
		}
		if (i.result && twin[i.result] && !constant[i.result]) {
			if (in_front) {
				pending.push_back(i.result);
			} else {
				convert(i.result);
			}
		}
	}

	out[3] = next;
	Vector<uint8_t> bytes;
	bytes.resize(out.size() * sizeof(uint32_t));
	memcpy(bytes.ptrw(), out.ptr(), bytes.size());
	return bytes;
}

Vector<uint8_t> Relaxer::relax(const Vector<uint8_t> &p_spirv) {
	if (!_parse((const uint32_t *)p_spirv.ptr(), p_spirv.size() / sizeof(uint32_t))) {
		return Vector<uint8_t>();
	}
	for (uint32_t id = 0; id < bound; id++) {
		if (constant[id]) {
			now[id] = range[id];
		}
	}
	uint32_t main = 0;
	for (const Instruction &i : code) {
		if (i.op == SpvOpEntryPoint) {
			main = function_of[arg(i, 2)];
		}
	}
	if (!main) {
		return Vector<uint8_t>();
	}
	_call(functions[main - 1]);
	if (failed) {
		return Vector<uint8_t>();
	}
	for (uint32_t v = 0; v < variables.size(); v++) {
		if (types[type_of[variables[v]]].storage == SpvStorageClassOutput) {
			const bool color = types[types[type_of[variables[v]]].pointee].components == 4;
			for (uint32_t c = 0; c < 4; c++) {
				// Alpha decides about coverage, which has to be the same as in the depth pass.
				loads[v].s[c] = color && c < 3 ? 1.0f : INFINITE;
			}
		}
	}
	_call_back(functions[main - 1], Influence());
	if (!_choose()) {
		return Vector<uint8_t>();
	}
	return _write();
}

} // namespace SpirvHalf

Vector<uint8_t> spirv_relax_to_half(const Vector<uint8_t> &p_spirv) {
	SpirvHalf::Relaxer relaxer;
	return relaxer.relax(p_spirv);
}
