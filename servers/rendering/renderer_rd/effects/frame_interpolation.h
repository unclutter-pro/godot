/**************************************************************************/
/*  frame_interpolation.h                                                 */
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

#include "servers/rendering/renderer_rd/pipeline_cache_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/frame_interpolation_prepare.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/frame_interpolation_probe.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#ifdef METAL_ENABLED
#include "servers/rendering/renderer_rd/effects/metal_fx.h"
#endif

#define RB_SCOPE_FRAME_INTERPOLATION SNAME("frame_interpolation")

namespace RendererRD {

// Keeps the last two finished pictures of a viewport (without its 2D content).
class RenderBufferFrameInterpolation : public RenderBufferCustomDataRD {
	GDCLASS(RenderBufferFrameInterpolation, RenderBufferCustomDataRD)

public:
	RID history[2]; // Owned by the render buffers.
	uint32_t current = 0; // The last real picture.
	bool history_valid = false;
	bool held = false; // The viewport was given an interpolated picture, history[current] is yet to be shown.
	bool failed = false;

#ifdef METAL_MFXFRAMEINTERPOLATION_ENABLED
	MFXFrameInterpolationContext *mfx_context = nullptr;
#endif

	void reset() {
		history_valid = false;
		held = false;
	}

	virtual void configure(RenderSceneBuffersRD *p_render_buffers) override {}
	virtual void free_data() override;

	virtual ~RenderBufferFrameInterpolation();
};

class FrameInterpolation {
public:
	enum Method {
		METHOD_NONE,
		METHOD_METALFX,
		METHOD_PROBE_BLEND,
		METHOD_PROBE_WARP,
	};

	struct CameraParameters {
		Projection projection;
		Transform3D transform;
		Projection prev_projection;
		Transform3D prev_transform;
		float z_near = 0.0;
		float z_far = 0.0;
		Vector2 jitter;
		double delta_time = 0.0;
	};

private:
	Method method = METHOD_NONE;

	struct PreparePushConstant {
		float reprojection[16];
		float pixel_size[2];
		int32_t sample_count;
		int32_t pad;
	};

	enum PrepareMode {
		PREPARE_MODE_SINGLE,
		PREPARE_MODE_MSAA,
		PREPARE_MODE_MAX
	};

	struct Prepare {
		FrameInterpolationPrepareShaderRD shader;
		RID shader_version;
		PipelineCacheRD pipelines[PREPARE_MODE_MAX];
	} prepare;

	struct ProbePushConstant {
		int32_t size[2];
		int32_t warp;
		int32_t pad;
	};

	struct Probe {
		FrameInterpolationProbeShaderRD shader;
		RID shader_version;
		RID pipeline;
	} probe;

#ifdef METAL_MFXFRAMEINTERPOLATION_ENABLED
	MFXFrameInterpolationEffect mfx_effect;
#endif

	void _prepare_motion(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_velocity, RID p_depth, int p_samples, const CameraParameters &p_camera);
	bool _interpolate(Ref<RenderSceneBuffersRD> p_render_buffers, Ref<RenderBufferFrameInterpolation> p_data, RID p_color, RID p_prev_color, RID p_dest, bool p_reset, const CameraParameters &p_camera);

public:
	static Method get_method();

	// Takes the finished picture out of the render target, and puts the one halfway from the previous picture in its place.
	// Velocities of -1 and below count as "not moving on its own".
	void process(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_velocity, RID p_depth, int p_samples, const CameraParameters &p_camera);

	FrameInterpolation();
	~FrameInterpolation();
};

} // namespace RendererRD
