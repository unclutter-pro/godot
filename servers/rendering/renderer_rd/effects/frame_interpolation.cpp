/**************************************************************************/
/*  frame_interpolation.cpp                                               */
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

#include "frame_interpolation.h"

#include "core/os/os.h"
#include "servers/rendering/renderer_rd/framebuffer_cache_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_globals.h"

using namespace RendererRD;

#define RB_TEX_HISTORY_0 SNAME("history_0")
#define RB_TEX_HISTORY_1 SNAME("history_1")
#define RB_TEX_MOTION SNAME("motion")
#define RB_TEX_MOTION_DEPTH SNAME("motion_depth")

void RenderBufferFrameInterpolation::free_data() {
	// Called when the render buffers are reconfigured, which frees all their textures.
	reset();
	failed = false;
	history[0] = RID();
	history[1] = RID();

#ifdef METAL_MFXFRAMEINTERPOLATION_ENABLED
	if (mfx_context) {
		memdelete(mfx_context);
		mfx_context = nullptr;
	}
#endif
}

RenderBufferFrameInterpolation::~RenderBufferFrameInterpolation() {
	free_data();
}

FrameInterpolation::Method FrameInterpolation::get_method() {
	static const Method method = []() {
		String probe = OS::get_singleton()->get_environment("GODOT_FRAME_INTERPOLATION_PROBE");
		if (probe == "warp") {
			return METHOD_PROBE_WARP;
		} else if (probe == "blend") {
			return METHOD_PROBE_BLEND;
		}
		return RD::get_singleton() && RD::get_singleton()->has_feature(RD::SUPPORTS_METALFX_FRAME_INTERPOLATION) ? METHOD_METALFX : METHOD_NONE;
	}();
	return method;
}

FrameInterpolation::FrameInterpolation() {
	method = get_method();

	{
		Vector<String> modes;
		modes.push_back("");
		modes.push_back("\n#define MODE_MSAA\n");
		prepare.shader.initialize(modes);
		prepare.shader_version = prepare.shader.version_create();

		RD::PipelineDepthStencilState depth_state;
		depth_state.enable_depth_test = true;
		depth_state.enable_depth_write = true;
		depth_state.depth_compare_operator = RD::COMPARE_OP_ALWAYS;

		for (int i = 0; i < PREPARE_MODE_MAX; i++) {
			prepare.pipelines[i].setup(prepare.shader.version_get_shader(prepare.shader_version, i), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), depth_state, RD::PipelineColorBlendState::create_disabled(), 0);
		}
	}

	if (method == METHOD_PROBE_BLEND || method == METHOD_PROBE_WARP) {
		Vector<String> modes;
		modes.push_back("");
		probe.shader.initialize(modes);
		probe.shader_version = probe.shader.version_create();
		probe.pipeline = RD::get_singleton()->compute_pipeline_create(probe.shader.version_get_shader(probe.shader_version, 0));
	}
}

FrameInterpolation::~FrameInterpolation() {
	for (int i = 0; i < PREPARE_MODE_MAX; i++) {
		prepare.pipelines[i].clear();
	}
	prepare.shader.version_free(prepare.shader_version);

	if (probe.shader_version.is_valid()) {
		probe.shader.version_free(probe.shader_version);
	}
}

void FrameInterpolation::_prepare_motion(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_velocity, RID p_depth, int p_samples, const CameraParameters &p_camera) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);

	Size2i size = p_render_buffers->get_internal_size();

	PreparePushConstant push_constant;
	memset(&push_constant, 0, sizeof(PreparePushConstant));
	Projection correction;
	correction.set_depth_correction(true, true, false);
	Projection reprojection = (correction * p_camera.prev_projection) * p_camera.prev_transform.affine_inverse() * p_camera.transform * (correction * p_camera.projection).inverse();
	MaterialStorage::store_camera(reprojection, push_constant.reprojection);
	push_constant.pixel_size[0] = 1.0 / size.width;
	push_constant.pixel_size[1] = 1.0 / size.height;
	push_constant.sample_count = p_samples;

	PrepareMode mode = p_samples > 1 ? PREPARE_MODE_MSAA : PREPARE_MODE_SINGLE;
	RID shader = prepare.shader.version_get_shader(prepare.shader_version, mode);
	ERR_FAIL_COND(shader.is_null());

	RID sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ sampler, p_depth }));
	RD::Uniform u_velocity(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ sampler, p_velocity }));

	RID framebuffer = FramebufferCacheRD::get_singleton()->get_cache(
			p_render_buffers->get_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION),
			p_render_buffers->get_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION_DEPTH));

	RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(framebuffer, RD::DRAW_IGNORE_COLOR_0 | RD::DRAW_CLEAR_DEPTH | RD::DRAW_CLEAR_STENCIL);
	RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, prepare.pipelines[mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(framebuffer)));
	RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, u_depth, u_velocity), 0);
	RD::get_singleton()->draw_list_set_push_constant(draw_list, &push_constant, sizeof(PreparePushConstant));
	RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
	RD::get_singleton()->draw_list_end();
}

bool FrameInterpolation::_interpolate(Ref<RenderSceneBuffersRD> p_render_buffers, Ref<RenderBufferFrameInterpolation> p_data, RID p_color, RID p_prev_color, RID p_dest, bool p_reset, const CameraParameters &p_camera) {
	RID motion = p_render_buffers->get_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION);
	Size2i target_size = p_render_buffers->get_target_size();

	switch (method) {
		case METHOD_METALFX: {
#ifdef METAL_MFXFRAMEINTERPOLATION_ENABLED
			RID depth = p_render_buffers->get_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION_DEPTH);
			Size2i internal_size = p_render_buffers->get_internal_size();

			if (p_data->mfx_context == nullptr) {
				MFXFrameInterpolationEffect::CreateParams create_params;
				create_params.input_size = internal_size;
				create_params.output_size = target_size;
				create_params.color_format = RD::get_singleton()->texture_get_format(p_color).format;
				create_params.depth_format = RD::get_singleton()->texture_get_format(depth).format;
				create_params.motion_format = RD::get_singleton()->texture_get_format(motion).format;
				create_params.output_format = create_params.color_format;
				p_data->mfx_context = mfx_effect.create_context(create_params);
				if (p_data->mfx_context == nullptr) {
					WARN_PRINT_ONCE("The MetalFX frame interpolator could not be created. Only rendered frames will be shown.");
					p_data->failed = true;
					return false;
				}
			}

			MFXFrameInterpolationEffect::Params params;
			params.color = p_color;
			params.prev_color = p_prev_color;
			params.depth = depth;
			params.motion = motion;
			params.dst = p_dest;
			params.motion_vector_scale = Vector2(internal_size); // From UV to pixels of the motion texture.
			params.jitter_offset = p_camera.jitter * Vector2(internal_size) * 0.5f;
			params.delta_time = MAX(float(p_camera.delta_time), 0.001f);
			params.z_near = p_camera.z_near;
			params.z_far = p_camera.z_far;
			params.fovy = Math::rad_to_deg(2.0 * Math::atan(1.0 / p_camera.projection.columns[1][1]));
			params.aspect = p_camera.projection.columns[1][1] / p_camera.projection.columns[0][0];
			params.reset = p_reset;
			mfx_effect.process(p_data->mfx_context, params);
			return true;
#else
			return false;
#endif
		} break;

		case METHOD_PROBE_BLEND:
		case METHOD_PROBE_WARP: {
			if (p_reset) {
				return true; // There is no internal history to fill.
			}

			UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
			ERR_FAIL_NULL_V(uniform_set_cache, false);
			MaterialStorage *material_storage = MaterialStorage::get_singleton();
			ERR_FAIL_NULL_V(material_storage, false);

			RID shader = probe.shader.version_get_shader(probe.shader_version, 0);
			ERR_FAIL_COND_V(shader.is_null(), false);

			RID linear_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
			RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
			RD::Uniform u_color(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ linear_sampler, p_color }));
			RD::Uniform u_prev_color(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ linear_sampler, p_prev_color }));
			RD::Uniform u_velocity(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest_sampler, motion }));
			RD::Uniform u_dest(RD::UNIFORM_TYPE_IMAGE, 0, p_dest);

			ProbePushConstant push_constant;
			memset(&push_constant, 0, sizeof(ProbePushConstant));
			push_constant.size[0] = target_size.width;
			push_constant.size[1] = target_size.height;
			push_constant.warp = method == METHOD_PROBE_WARP;

			RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
			RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, probe.pipeline);
			RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 0, u_color, u_prev_color, u_velocity), 0);
			RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader, 1, u_dest), 1);
			RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(ProbePushConstant));
			RD::get_singleton()->compute_list_dispatch_threads(compute_list, target_size.width, target_size.height, 1);
			RD::get_singleton()->compute_list_end();
			return true;
		} break;

		default: {
			return false;
		}
	}
}

void FrameInterpolation::process(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_velocity, RID p_depth, int p_samples, const CameraParameters &p_camera) {
	Ref<RenderBufferFrameInterpolation> data = p_render_buffers->get_custom_data(RB_SCOPE_FRAME_INTERPOLATION);
	ERR_FAIL_COND(data.is_null());

	data->held = false;
	if (data->failed) {
		return;
	}

	RENDER_TIMESTAMP("Frame Interpolation");
	RD::get_singleton()->draw_command_begin_label("Frame Interpolation");

	RID target = TextureStorage::get_singleton()->render_target_get_rd_texture(p_render_buffers->get_render_target());
	Size2i target_size = p_render_buffers->get_target_size();

	if (data->history[0].is_null()) {
		RD::DataFormat color_format = RD::get_singleton()->texture_get_format(target).format;
		const uint32_t color_usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		data->history[0] = p_render_buffers->create_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_HISTORY_0, color_format, color_usage, RD::TEXTURE_SAMPLES_1, target_size, 1);
		data->history[1] = p_render_buffers->create_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_HISTORY_1, color_format, color_usage, RD::TEXTURE_SAMPLES_1, target_size, 1);

		p_render_buffers->create_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION, RenderSceneBuffersRD::get_velocity_format(), RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT, RD::TEXTURE_SAMPLES_1, Size2i(), 1);
		// Not the format of the resolved depth: MetalFX is known to accept the same one the temporal scaler gets.
		p_render_buffers->create_texture(RB_SCOPE_FRAME_INTERPOLATION, RB_TEX_MOTION_DEPTH, RenderSceneBuffersRD::get_depth_format(false, false, true), RenderSceneBuffersRD::get_depth_usage_bits(false, false, true), RD::TEXTURE_SAMPLES_1, Size2i(), 1);
	}

	_prepare_motion(p_render_buffers, p_velocity, p_depth, p_samples, p_camera);

	const uint32_t next = data->current ^ 1;
	RD::get_singleton()->texture_copy(target, data->history[next], Vector3(), Vector3(), Vector3(target_size.x, target_size.y, 1), 0, 0, 0, 0);

	if (data->history_valid) {
		data->held = _interpolate(p_render_buffers, data, data->history[next], data->history[data->current], target, false, p_camera);
	} else {
		// Start over from this picture. The result is of no use and goes where the next picture will be stored.
		_interpolate(p_render_buffers, data, data->history[next], data->history[next], data->history[data->current], true, p_camera);
	}

	data->current = next;
	data->history_valid = !data->failed;

	RD::get_singleton()->draw_command_end_label();
}
