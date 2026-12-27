#[vertex]

#version 450

#VERSION_DEFINES

void main() {
	vec2 base_arr[3] = vec2[](vec2(-1.0, -1.0), vec2(-1.0, 3.0), vec2(3.0, -1.0));
	gl_Position = vec4(base_arr[gl_VertexIndex], 0.0, 1.0);
}

#[fragment]

#version 450

#VERSION_DEFINES

#include "motion_vector_inc.glsl"

#ifdef MODE_MSAA
layout(set = 0, binding = 0) uniform sampler2DMS source_depth;
layout(set = 0, binding = 1) uniform sampler2DMS source_velocity;
#else
layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_velocity;
#endif

layout(push_constant, std430) uniform Params {
	mat4 reprojection;
	vec2 pixel_size;
	int sample_count;
	int pad;
}
params;

layout(location = 0) out vec2 out_velocity;

void main() {
	ivec2 pos = ivec2(gl_FragCoord.xy);

	// Averaging samples across an edge gives a surface and a movement that exist nowhere. Take the nearest one.
	float depth = texelFetch(source_depth, pos, 0).r;
	int nearest = 0;
#ifdef MODE_MSAA
	for (int i = 1; i < params.sample_count; i++) {
		float sample_depth = texelFetch(source_depth, pos, i).r;
		if (sample_depth > depth) { // Reverse Z.
			depth = sample_depth;
			nearest = i;
		}
	}
#endif

	vec2 velocity = texelFetch(source_velocity, pos, nearest).rg;
	if (depth <= 0.0 || all(lessThanEqual(velocity, vec2(-1.0)))) {
		// Nothing that moves on its own was drawn here, only the camera counts.
		velocity = derive_motion_vector((vec2(pos) + 0.5) * params.pixel_size, depth, params.reprojection);
	}

	out_velocity = velocity;
	gl_FragDepth = depth;
}
